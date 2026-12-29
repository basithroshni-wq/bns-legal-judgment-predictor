import os
from typing import Optional, Dict, Any, List
from src.core.schema import LegalIngredients, JudgmentPredictionReport, NearestMissReport
from src.core.ipc_bns_aligner import IPC_BNS_Aligner
from src.core.document_reader import DocumentReader
from src.stage1_understanding.extractor import IngredientExtractor
from src.stage1_understanding.validator import FactValidator
from src.stage2_graph.graph_builder import GraphBuilder
from src.stage2_graph.case_base_kg import CaseBaseLegalKG
from src.stage3_retrieval.pagerank_similarity import PersonalizedPageRankSimilarity
from src.stage3_retrieval.wl_kernel import WeisfeilerLehmanGraphKernel
from src.stage3_retrieval.optimal_transport import OptimalTransportGraphSimilarity
from src.stage3_retrieval.bm25_similarity import BM25Similarity
from src.stage3_retrieval.rank_fusion import LearnedRankFusion
from src.stage4_prediction.label_propagation import LabelPropagation
from src.stage4_prediction.statute_mask import StatuteConstraintMasker
from src.stage4_prediction.nearest_miss import NearestMissFinder
from src.stage4_prediction.confidence_gate import ConfidenceGate
from src.stage4_prediction.summarizer import LegalSummarizer
from src.stage4_prediction.neural_charge_head import NeuralChargeHead
from src.stage4_prediction.conformal import SplitConformalCalibrator
from src.stage4_prediction.counterfactual import CounterfactualEngine
from src.stage4_prediction.bns_zero_shot import BNSZeroShotMatcher

class LegalJudgementPredictorPipeline:
    """
    Master 4-Stage End-to-End Pipeline for BNS-Aware, Statute-Constrained,
    and Explainable Legal Judgment Prediction for Indian Criminal Law.
    """
    def __init__(
        self,
        mapping_path: Optional[str] = None,
        seed_cases_path: Optional[str] = None,
        extra_cases_paths: Optional[List[str]] = None,
        coarse_top_n: int = 60,
        llm_callable=None,
        merge_strategy: str = "hybrid",
        summary_llm_callable=None,
        neural_model_dir: Optional[str] = None,
    ):
        self.aligner = IPC_BNS_Aligner(mapping_path)
        self.extractor = IngredientExtractor(llm_callable=llm_callable, merge_strategy=merge_strategy)
        self.validator = FactValidator()
        self.builder = GraphBuilder()
        self.case_base = CaseBaseLegalKG(seed_cases_path, extra_paths=extra_cases_paths)
        self.coarse_top_n = max(10, int(coarse_top_n))
        
        # Retrieval components (graph + lexical BM25, no cosine)
        self.ppr = PersonalizedPageRankSimilarity()
        self.wl_kernel = WeisfeilerLehmanGraphKernel(iterations=2)
        self.ot = OptimalTransportGraphSimilarity(alpha=0.5)
        self.bm25 = BM25Similarity()
        self.fusion = LearnedRankFusion()

        # Prediction, constraint, explanation & summariser components
        self.label_prop = LabelPropagation(self.case_base)
        self.masker = StatuteConstraintMasker(self.aligner)
        self.nearest_miss_finder = NearestMissFinder(self.case_base)
        self.confidence_gate = ConfidenceGate()
        self.summarizer = LegalSummarizer()
        self.summary_llm_callable = summary_llm_callable
        self.neural_head = NeuralChargeHead(model_dir=neural_model_dir)
        self.bns_zero_shot = BNSZeroShotMatcher(mapping_path=mapping_path)
        self.conformal = SplitConformalCalibrator(target_coverage=0.90)
        self.counterfactual_engine = CounterfactualEngine(
            aligner=self.aligner,
            builder=self.builder,
            ppr=self.ppr,
            wl_kernel=self.wl_kernel,
            ot=self.ot,
            fusion=self.fusion,
            label_prop=self.label_prop,
            masker=self.masker,
        )

    def predict_from_pdf(
        self,
        pdf_input,
        query_date: str = "2024-08-01",
        top_k: int = 4,
        enable_ocr: bool = False,
    ) -> JudgmentPredictionReport:
        """Extracts clean text from a PDF file path or bytes and runs the 4-stage prognosis."""
        fir_text = DocumentReader.extract_text_from_pdf(pdf_input, enable_ocr=enable_ocr)
        return self.predict(fir_text=fir_text, query_date=query_date, top_k=top_k)

    def predict_from_file(
        self,
        file_input,
        filename: str,
        query_date: str = "2024-08-01",
        top_k: int = 4,
        enable_ocr: bool = False,
    ) -> JudgmentPredictionReport:
        """Unified ingestion entrypoint for PDF, DOCX, and TXT case documents."""
        text = DocumentReader.extract_text(file_input, filename=filename, enable_ocr=enable_ocr)
        return self.predict(fir_text=text, query_date=query_date, top_k=top_k)

    def predict(
        self,
        fir_text: str,
        query_date: str = "2024-08-01",
        user_ingredients: Optional[LegalIngredients] = None,
        top_k: int = 4,
        strip_verdict: bool = True,
    ) -> JudgmentPredictionReport:
        """
        Executes the full 4-stage pipeline + grounded legal summariser on input FIR/judgment text.
        """
        verdict_stripped = False
        working_text = fir_text
        if strip_verdict:
            facts_only, _verdict, verdict_stripped = DocumentReader.split_facts_and_verdict(fir_text)
            if verdict_stripped:
                working_text = facts_only

        # Stage 1: FIR Understanding
        if user_ingredients:
            raw_ingredients = user_ingredients
            extractor_used = "user_provided"
        else:
            raw_ingredients = self.extractor.extract(working_text)
            extractor_used = self.extractor.last_source

        sanitized_ingredients, audit_logs = self.validator.validate(working_text, raw_ingredients)

        # Stage 2: Graph Construction & Temporal Guard
        query_graph = self.builder.build_query_graph(sanitized_ingredients)
        admissible_precedents = self.case_base.get_admissible_precedents(query_date=query_date)

        # Stage 3: Hybrid Graph + Lexical BM25 Retrieval (no cosine)
        # 2-stage coarse-to-fine shortlisting keeps CPU fast when corpus > 80 cases
        s_ppr = self.ppr.compute_similarity(sanitized_ingredients.model_dump(), admissible_precedents)
        s_bm25 = self.bm25.compute_similarity(working_text, admissible_precedents)
        if len(admissible_precedents) > 80:
            shortlist_ids = {cid for cid, _ in s_ppr[: self.coarse_top_n]} | {cid for cid, _ in s_bm25[: self.coarse_top_n]}
            fine_pool = [item for item in admissible_precedents if item[0] in shortlist_ids]
            s_ppr = [pair for pair in s_ppr if pair[0] in shortlist_ids]
            s_bm25 = [pair for pair in s_bm25 if pair[0] in shortlist_ids]
        else:
            fine_pool = admissible_precedents
        s_wl = self.wl_kernel.compute_similarity(query_graph, fine_pool)
        s_ot = self.ot.compute_similarity(query_graph, fine_pool)
        fused_ranked = self.fusion.fuse_rankings(s_ppr, s_wl, s_ot, top_k=top_k, bm25_scores=s_bm25)
        calibrated_ranked = self.fusion.compute_raw_support(
            fused_ranked, s_ppr, s_wl, s_ot, bm25_scores=s_bm25
        )

        # Stage 4: Prediction, Constraints & Explanation
        raw_propagation = self.label_prop.propagate_outcomes(calibrated_ranked)
        pred_ipc = list(raw_propagation["predicted_ipc"])
        raw_sentence_bucket = raw_propagation["sentence_bucket"]

        # Optional fine-tuned InLegalBERT fusion (only active when weights exist)
        # Neuro-symbolic consistency guard: never fuse fatal-only homicide charges when death_caused=False
        _FATAL_ONLY_IPC = {"300", "302", "303", "304", "304A", "304B", "306", "396"}
        neural_charge_list: List[Dict[str, Any]] = []
        if self.neural_head.available:
            neural_preds = self.neural_head.predict_charges(working_text, top_k=5)
            for sec, prob in neural_preds:
                stat = self.aligner.get_by_ipc(sec)
                contradicts_facts = (
                    (not sanitized_ingredients.death_caused and sec in _FATAL_ONLY_IPC)
                    or (
                        sanitized_ingredients.weapon_category == "vehicle"
                        and not sanitized_ingredients.intent_premeditated
                        and sec in {"300", "302", "303", "304", "307"}
                    )
                )
                can_fuse = bool(prob >= self.neural_head.threshold and stat is not None and not contradicts_facts)
                neural_charge_list.append({
                    "ipc": sec,
                    "bns": stat.bns if stat else None,
                    "title": stat.title if stat else None,
                    "probability": round(float(prob), 4),
                    "fused": can_fuse,
                })
                if can_fuse and sec not in pred_ipc:
                    pred_ipc.append(sec)

        # Enforce hard statutory bounds (0% violations)
        statute_result = self.masker.mask_and_constrain(pred_ipc, raw_sentence_bucket)

        # Split Conformal Prediction Set (strictly clipped to statutory allowed buckets)
        sentence_dist = raw_propagation.get("sentence_distribution", {})
        pred_set, _q_hat, conf_abstain = self.conformal.predict_set(
            sentence_dist, allowed_buckets=statute_result["allowed_buckets"]
        )

        # Check confidence gate using uninflated raw multi-signal similarities
        conf_score, abstain, abstain_reason = self.confidence_gate.evaluate(
            calibrated_ranked, raw_propagation["charge_distribution"]
        )
        if conf_abstain and not abstain:
            abstain = True
            abstain_reason = (
                f"Conformal prediction set is wide ({pred_set}; target "
                f"{int(self.conformal.target_coverage*100)}% coverage). Needs human review."
            )

        # Nearest-miss historical precedent + single-factor "What-If" counterfactuals
        primary_charge = pred_ipc[0] if pred_ipc else "302"
        nearest_miss = self.nearest_miss_finder.find_nearest_miss(
            sanitized_ingredients, calibrated_ranked, primary_charge
        )
        what_ifs = self.counterfactual_engine.generate(
            base_ingredients=sanitized_ingredients,
            base_ipc=pred_ipc,
            base_bucket=statute_result["final_imprisonment_bucket"],
            admissible_precedents=fine_pool,
            top_k=top_k,
        )

        # Formulate Precedent Summary List
        retrieved_summary = []
        for cid, sim in calibrated_ranked:
            meta = self.case_base.case_metadata.get(cid, {})
            out = self.case_base.reveal_outcome(cid)
            retrieved_summary.append({
                "case_id": cid,
                "title": meta.get("title", cid),
                "decision_date": meta.get("decision_date"),
                "similarity_score": round(sim, 3),
                "ipc_charges": out.get("ipc_charges", []),
                "bns_charges": out.get("bns_charges", []),
                "sentence_bucket": out.get("imprisonment_bucket")
            })

        # Zero-shot BNS provision transfer over official definitions (BM25 default, CPU-safe)
        zs_cues = [working_text]
        if sanitized_ingredients.death_caused:
            zs_cues.append("murder murder" if sanitized_ingredients.intent_premeditated else "culpable homicide")
        if sanitized_ingredients.weapon_category == "vehicle":
            zs_cues.append("rash negligent driving vehicle")
        if sanitized_ingredients.weapon_category == "firearm" and not sanitized_ingredients.death_caused:
            zs_cues.append("attempt murder shoots gun")
        for tag in sanitized_ingredients.offence_tags:
            zs_cues.append(tag.replace("_", " "))
        zero_shot_bns = self.bns_zero_shot.match(" ".join(zs_cues), top_k=3)

        # Grounded Legal Summariser (verbatim extractive + optional audited LLM rewrite)
        summary_out = self.summarizer.summarize(
            fir_text=working_text,
            ingredients=sanitized_ingredients,
            pred_ipc=pred_ipc,
            statute_result=statute_result,
            fine_bucket=raw_propagation["fine_bucket"],
            confidence_score=conf_score,
            abstain=abstain,
            abstain_reason=abstain_reason if abstain else None,
            retrieved_precedents=retrieved_summary,
            nearest_miss=nearest_miss,
            num_admissible=len(admissible_precedents),
            llm_text_callable=self.summary_llm_callable,
        )

        return JudgmentPredictionReport(
            ipc_charges=pred_ipc,
            bns_charges=statute_result["bns_charges"],
            charge_titles=statute_result["charge_titles"],
            imprisonment_bucket=statute_result["final_imprisonment_bucket"],
            imprisonment_years_range=statute_result["imprisonment_range_str"],
            fine_bucket=raw_propagation["fine_bucket"],
            cognizable=statute_result["cognizable"],
            bailable=statute_result["bailable"],
            court_tier=statute_result["court_tier"],
            community_service_eligible=statute_result["community_service"],
            confidence_score=round(conf_score, 3),
            abstain=abstain,
            abstain_reason=abstain_reason if abstain else None,
            case_summary=summary_out["case_summary"],
            judicial_rationale=summary_out["judicial_rationale"],
            key_sentences=summary_out["key_sentences"],
            executive_brief=summary_out["executive_brief"],
            markdown_report=summary_out["markdown_report"],
            summary_mode=summary_out["summary_mode"],
            summary_audit_logs=summary_out["summary_audit_logs"],
            verdict_text_stripped=verdict_stripped,
            sentence_prediction_set=pred_set,
            conformal_coverage_target=self.conformal.target_coverage,
            what_if_counterfactuals=what_ifs,
            zero_shot_bns_matches=zero_shot_bns,
            neural_charge_predictions=neural_charge_list,
            nearest_miss=nearest_miss,
            retrieved_precedents=retrieved_summary,
            extractor_used=extractor_used,
            validation_logs=audit_logs,
            extracted_ingredients=sanitized_ingredients.model_dump()
        )
