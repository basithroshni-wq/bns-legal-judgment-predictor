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

class LegalJudgementPredictorPipeline:
    """
    Master 4-Stage End-to-End Pipeline for BNS-Aware, Statute-Constrained,
    and Explainable Legal Judgment Prediction for Indian Criminal Law.
    """
    def __init__(
        self,
        mapping_path: Optional[str] = None,
        seed_cases_path: Optional[str] = None,
        llm_callable=None,
        merge_strategy: str = "hybrid",
    ):
        self.aligner = IPC_BNS_Aligner(mapping_path)
        self.extractor = IngredientExtractor(llm_callable=llm_callable, merge_strategy=merge_strategy)
        self.validator = FactValidator()
        self.builder = GraphBuilder()
        self.case_base = CaseBaseLegalKG(seed_cases_path)
        
        # Retrieval components (graph + lexical BM25, no cosine)
        self.ppr = PersonalizedPageRankSimilarity()
        self.wl_kernel = WeisfeilerLehmanGraphKernel(iterations=2)
        self.ot = OptimalTransportGraphSimilarity(alpha=0.5)
        self.bm25 = BM25Similarity()
        self.fusion = LearnedRankFusion()

        # Prediction & constraint components
        self.label_prop = LabelPropagation(self.case_base)
        self.masker = StatuteConstraintMasker(self.aligner)
        self.nearest_miss_finder = NearestMissFinder(self.case_base)
        self.confidence_gate = ConfidenceGate()

    def predict_from_pdf(
        self,
        pdf_input,
        query_date: str = "2024-08-01",
        top_k: int = 4
    ) -> JudgmentPredictionReport:
        """
        Extracts clean text directly from a PDF file path or bytes and runs the 4-stage prognosis.
        """
        fir_text = DocumentReader.extract_text_from_pdf(pdf_input)
        return self.predict(fir_text=fir_text, query_date=query_date, top_k=top_k)

    def predict(
        self,
        fir_text: str,
        query_date: str = "2024-08-01",
        user_ingredients: Optional[LegalIngredients] = None,
        top_k: int = 4
    ) -> JudgmentPredictionReport:
        """
        Executes the full 4-stage pipeline on input FIR text.
        """
        # Stage 1: FIR Understanding
        if user_ingredients:
            raw_ingredients = user_ingredients
            extractor_used = "user_provided"
        else:
            raw_ingredients = self.extractor.extract(fir_text)
            extractor_used = self.extractor.last_source

        sanitized_ingredients, audit_logs = self.validator.validate(fir_text, raw_ingredients)

        # Stage 2: Graph Construction & Temporal Guard
        query_graph = self.builder.build_query_graph(sanitized_ingredients)
        admissible_precedents = self.case_base.get_admissible_precedents(query_date=query_date)

        # Stage 3: Hybrid Graph + Lexical BM25 Retrieval (no cosine)
        s_ppr = self.ppr.compute_similarity(sanitized_ingredients.model_dump(), admissible_precedents)
        s_wl = self.wl_kernel.compute_similarity(query_graph, admissible_precedents)
        s_ot = self.ot.compute_similarity(query_graph, admissible_precedents)
        s_bm25 = self.bm25.compute_similarity(fir_text, admissible_precedents)
        fused_ranked = self.fusion.fuse_rankings(s_ppr, s_wl, s_ot, top_k=top_k, bm25_scores=s_bm25)
        calibrated_ranked = self.fusion.compute_raw_support(
            fused_ranked, s_ppr, s_wl, s_ot, bm25_scores=s_bm25
        )

        # Stage 4: Prediction, Constraints & Explanation
        raw_propagation = self.label_prop.propagate_outcomes(calibrated_ranked)
        pred_ipc = raw_propagation["predicted_ipc"]
        raw_sentence_bucket = raw_propagation["sentence_bucket"]

        # Enforce hard statutory bounds (0% violations)
        statute_result = self.masker.mask_and_constrain(pred_ipc, raw_sentence_bucket)

        # Check confidence gate using uninflated raw multi-signal similarities
        conf_score, abstain, abstain_reason = self.confidence_gate.evaluate(
            calibrated_ranked, raw_propagation["charge_distribution"]
        )

        # Nearest-miss counterfactual explanation
        primary_charge = pred_ipc[0] if pred_ipc else "302"
        nearest_miss = self.nearest_miss_finder.find_nearest_miss(
            sanitized_ingredients, calibrated_ranked, primary_charge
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

        # Formulate executive summaries
        case_summary = (
            f"Crime occurred with weapon '{sanitized_ingredients.weapon_raw or sanitized_ingredients.weapon_type}' "
            f"(category: {sanitized_ingredients.weapon_category}) causing "
            f"'{sanitized_ingredients.injury_severity}' (Death caused: {sanitized_ingredients.death_caused}). "
            f"Incident involved {sanitized_ingredients.num_accused} accused with "
            f"premeditated intent = {sanitized_ingredients.intent_premeditated}."
        )
        if sanitized_ingredients.offence_tags:
            case_summary += f" Detected offence signals: {', '.join(sanitized_ingredients.offence_tags)}."

        rationale = (
            f"Predicted charges {statute_result['bns_charges']} (IPC {pred_ipc}) derived via hybrid "
            f"graph + BM25 similarity over {len(admissible_precedents)} historical precedents. "
            f"Imprisonment constrained to statutory range of {statute_result['imprisonment_range_str']}. "
            f"Offence is { 'Cognizable' if statute_result['cognizable'] else 'Non-Cognizable' } and "
            f"{ 'Bailable' if statute_result['bailable'] else 'Non-Bailable' } under trial jurisdiction of "
            f"{statute_result['court_tier']} Court."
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
            case_summary=case_summary,
            judicial_rationale=rationale,
            nearest_miss=nearest_miss,
            retrieved_precedents=retrieved_summary,
            extractor_used=extractor_used,
            validation_logs=audit_logs,
            extracted_ingredients=sanitized_ingredients.model_dump()
        )
