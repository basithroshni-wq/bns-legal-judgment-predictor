import json
import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple
from src.core.schema import LegalIngredients, NearestMissReport

# Abbreviations common in Indian FIRs/judgments that should not trigger sentence splits
_ABBREV_PATTERNS = [
    r"\bSec\.", r"\bS\.", r"\bNo\.", r"\bDt\.", r"\bMr\.", r"\bMrs\.", r"\bMs\.",
    r"\bDr\.", r"\bShri\.", r"\bSmt\.", r"\bRs\.", r"\bP\.S\.", r"\bS\.O\.", r"\bOrs\.",
    r"\bAnr\.", r"\bv\.", r"\bvs\.", r"\bU/s\.", r"\bC\.R\.", r"\bF\.I\.R\.",
]
_DOT_PLACEHOLDER = "<DOT>"


def split_legal_sentences(text: str) -> List[str]:
    """Splits Indian legal text into clean sentences while preserving abbreviations and decimals."""
    if not text or not text.strip():
        return []
    protected = text
    for pat in _ABBREV_PATTERNS:
        protected = re.sub(pat, lambda m: m.group(0).replace(".", _DOT_PLACEHOLDER), protected, flags=re.IGNORECASE)
    # Protect dates/decimals like 12.08.2024 or 4.2 lakh
    protected = re.sub(r"(\d)\.(\d)", rf"\1{_DOT_PLACEHOLDER}\2", protected)
    # Split on sentence-ending punctuation or paragraph breaks
    raw_parts = re.split(r"(?<=[.!?])\s+|\n{2,}", protected)
    sentences = []
    for part in raw_parts:
        s = part.replace(_DOT_PLACEHOLDER, ".").strip()
        s = re.sub(r"\s+", " ", s)
        if len(s) >= 20:
            sentences.append(s)
    return sentences if sentences else [re.sub(r"\s+", " ", text).strip()]


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 2]


class LegalSummarizer:
    """
    Stage 4 Grounded Legal Summariser.
      1. Extractive Mode (default, CPU, 0% hallucination): scores sentences by lexical salience
         + overlap with verified ingredients and evidence_spans, keeping verbatim source quotes.
      2. Optional Grounded LLM Mode: rewrites the verified ExecutiveBrief into judge-style prose
         and audits output against hallucinated IPC/BNS sections or death/survival contradictions.
    """

    def __init__(self, max_sentences: int = 4):
        self.max_sentences = max_sentences

    def select_key_sentences(
        self,
        fir_text: str,
        ingredients: LegalIngredients,
        max_sentences: Optional[int] = None,
    ) -> List[str]:
        """Selects top salient verbatim sentences in their original chronological order."""
        limit = max_sentences or self.max_sentences
        sentences = split_legal_sentences(fir_text)
        if len(sentences) <= limit:
            return sentences

        # Corpus-level term frequencies inside the document for lightweight salience weighting
        doc_tokens = [_tokenize(s) for s in sentences]
        df: Counter = Counter()
        for toks in doc_tokens:
            for t in set(toks):
                df[t] += 1
        n_sents = len(sentences)

        # Build high-value grounding cues from verified ingredients & evidence spans
        grounding_cues = set()
        for val in (ingredients.evidence_spans or {}).values():
            grounding_cues.update(_tokenize(val))
        for raw in [ingredients.weapon_raw, ingredients.injury_raw]:
            if raw:
                grounding_cues.update(_tokenize(raw))
        if ingredients.property_value > 0:
            grounding_cues.update({"lakh", "crore", "rupees", "rs", "inr", "cash", "worth", "looted", "stolen", "swindled"})
        if ingredients.death_caused:
            grounding_cues.update({"dead", "death", "died", "killed", "succumbed", "expired", "fatal", "lifeless", "body", "murder"})

        scored: List[Tuple[int, float]] = []
        for idx, (sent, toks) in enumerate(zip(sentences, doc_tokens)):
            if not toks:
                scored.append((idx, 0.0))
                continue
            tf = Counter(toks)
            salience = sum(
                (1.0 + math.log(count)) * math.log((n_sents + 1.0) / (df[tok] + 1.0) + 1.0)
                for tok, count in tf.items()
            ) / (len(toks) ** 0.5)

            # Strong boost for overlap with verified evidence cues
            overlap = len(set(toks) & grounding_cues)
            cue_boost = 1.6 * overlap
            # Mild positional preference for opening factual sentence
            pos_boost = 0.6 if idx == 0 else 0.0
            scored.append((idx, salience + cue_boost + pos_boost))

        top_indices = sorted(
            [idx for idx, _ in sorted(scored, key=lambda kv: kv[1], reverse=True)[:limit]]
        )
        return [sentences[i] for i in top_indices]

    @staticmethod
    def _verify_summary_consistency(
        summary_text: str,
        allowed_ipc: List[str],
        allowed_bns: List[str],
        death_caused: bool,
    ) -> Tuple[bool, List[str]]:
        """
        Post-generation guard blocking hallucinated IPC/BNS section numbers or
        death/survival contradictions in optional LLM-generated narrative summaries.
        """
        issues: List[str] = []
        s_lower = (summary_text or "").lower()
        if not s_lower.strip():
            return False, ["LLM summary was empty; reverted to extractive summary."]

        allowed_ipc_set = {c.upper() for c in allowed_ipc}
        allowed_bns_set = {c.upper() for c in allowed_bns}

        # Check cited IPC sections
        for m in re.finditer(r"(?i)\bIPC\s*(?:sec(?:tion)?\.?\s*)?([0-9]{2,3}[A-Z]?)\b", summary_text):
            sec = m.group(1).upper()
            if sec not in allowed_ipc_set:
                issues.append(f"SUMMARY_GUARD: Hallucinated IPC section '{sec}' (allowed: {sorted(allowed_ipc_set)}).")

        # Check cited BNS sections
        for m in re.finditer(r"(?i)\bBNS\s*(?:sec(?:tion)?\.?\s*)?([0-9]{1,3}(?:\([0-9]+\))?)\b", summary_text):
            sec = m.group(1).upper()
            if sec not in allowed_bns_set:
                issues.append(f"SUMMARY_GUARD: Hallucinated BNS section '{sec}' (allowed: {sorted(allowed_bns_set)}).")

        # Check death vs survival consistency
        if not death_caused:
            death_claims = re.search(
                r"\b(victim died|succumbed to death|killed the victim|caused (?:immediate |the )?death|fatal death|dead body)\b",
                s_lower,
            )
            if death_claims:
                issues.append(f"SUMMARY_GUARD: Contradicts death_caused=False ('{death_claims.group(0)}').")

        return len(issues) == 0, issues

    def summarize(
        self,
        fir_text: str,
        ingredients: LegalIngredients,
        pred_ipc: List[str],
        statute_result: Dict[str, Any],
        fine_bucket: str,
        confidence_score: float,
        abstain: bool,
        abstain_reason: Optional[str],
        retrieved_precedents: List[Dict[str, Any]],
        nearest_miss: Optional[NearestMissReport] = None,
        num_admissible: int = 0,
        llm_text_callable: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        """
        Builds a grounded ExecutiveBrief, verbatim key sentences, readable case_summary,
        judicial_rationale, and downloadable Markdown report.
        """
        key_sentences = self.select_key_sentences(fir_text, ingredients)
        bns_charges = statute_result["bns_charges"]
        charge_titles = statute_result["charge_titles"]

        # Structured 6-section brief
        key_elements: Dict[str, Any] = {
            "weapon": f"{ingredients.weapon_raw or ingredients.weapon_type} (category: {ingredients.weapon_category})",
            "injury_severity": ingredients.injury_raw or ingredients.injury_severity,
            "death_caused": ingredients.death_caused,
            "intent_premeditated": ingredients.intent_premeditated,
            "num_accused": ingredients.num_accused,
            "victim_profile": f"age={ingredients.victim_age or 'unknown'}, gender={ingredients.victim_gender}",
            "property_value_inr": ingredients.property_value,
            "offence_tags": ingredients.offence_tags,
        }

        statutory_assessment: Dict[str, Any] = {
            "ipc_charges": pred_ipc,
            "bns_charges": bns_charges,
            "charge_titles": charge_titles,
            "imprisonment_bucket": statute_result["final_imprisonment_bucket"],
            "imprisonment_range": statute_result["imprisonment_range_str"],
            "fine_bucket": fine_bucket,
            "cognizable": statute_result["cognizable"],
            "bailable": statute_result["bailable"],
            "court_tier": statute_result["court_tier"],
            "community_service_eligible": statute_result["community_service"],
        }

        counterfactual_note = (
            f"Nearest-miss precedent '{nearest_miss.precedent_title}' "
            f"(sim {int(nearest_miss.similarity_score * 100)}%) diverged: {nearest_miss.legal_rationale}"
            if nearest_miss
            else "No conflicting high-similarity nearest-miss precedent was found."
        )

        uncertainty_note = (
            f"ABSTAIN / NEEDS HUMAN REVIEW ({int(confidence_score * 100)}%): {abstain_reason}"
            if abstain
            else f"Consistent precedent consensus ({int(confidence_score * 100)}% confidence)."
        )

        executive_brief = {
            "facts_digest": key_sentences,
            "key_elements": key_elements,
            "statutory_assessment": statutory_assessment,
            "precedent_basis": [
                {
                    "case_id": p["case_id"],
                    "title": p["title"],
                    "decision_date": p["decision_date"],
                    "similarity_score": p["similarity_score"],
                    "bns_charges": p["bns_charges"],
                    "sentence_bucket": p["sentence_bucket"],
                }
                for p in retrieved_precedents
            ],
            "counterfactual_note": counterfactual_note,
            "uncertainty_note": uncertainty_note,
        }

        # Readable extractive narrative summary (100% grounded)
        extractive_summary = " ".join(key_sentences)
        if not extractive_summary:
            extractive_summary = (
                f"Incident involved weapon '{ingredients.weapon_raw or ingredients.weapon_type}' "
                f"with injury '{ingredients.injury_severity}' (death caused: {ingredients.death_caused})."
            )

        judicial_rationale = (
            f"Predicted charges BNS {bns_charges} (IPC {pred_ipc}) derived via hybrid "
            f"graph + BM25 similarity over {num_admissible} chronologically admissible precedents. "
            f"Imprisonment constrained to statutory range of {statute_result['imprisonment_range_str']}. "
            f"Offence is {'Cognizable' if statute_result['cognizable'] else 'Non-Cognizable'} and "
            f"{'Bailable' if statute_result['bailable'] else 'Non-Bailable'} under "
            f"{statute_result['court_tier']} Court jurisdiction. {uncertainty_note}"
        )

        summary_mode = "extractive_offline"
        audit_logs: List[str] = []
        final_summary = extractive_summary

        # Optional grounded LLM narrative rewrite (strictly audited)
        if llm_text_callable is not None:
            prompt = (
                "Write a concise, objective 3-sentence legal case brief strictly from the verified facts below. "
                "Do NOT invent any facts, names, dates, or IPC/BNS sections outside the provided list.\n\n"
                f"Verified Key Facts:\n{json.dumps(key_elements, ensure_ascii=False)}\n"
                f"Verbatim FIR Excerpts:\n- " + "\n- ".join(key_sentences) + "\n"
                f"Allowed IPC: {pred_ipc} | Allowed BNS: {bns_charges}\n"
                f"Statutory Range: {statute_result['imprisonment_range_str']}\n\n"
                "Brief:"
            )
            try:
                candidate = (llm_text_callable(prompt) or "").strip()
                ok, issues = self._verify_summary_consistency(
                    candidate, pred_ipc, bns_charges, ingredients.death_caused
                )
                if ok:
                    final_summary = candidate
                    summary_mode = "llm_grounded"
                else:
                    audit_logs.extend(issues)
                    audit_logs.append("SUMMARY_FALLBACK: Reverted to 100% verbatim extractive summary.")
            except Exception as exc:
                audit_logs.append(f"SUMMARY_FALLBACK: LLM summariser failed ({exc}); used extractive summary.")

        # Downloadable Markdown brief
        md_lines = [
            "# Legal Judgment Prediction — Executive Case Brief",
            "",
            "## 1. Facts Digest (Verbatim Excerpts)",
            *[f"- {s}" for s in key_sentences],
            "",
            "## 2. Case Summary",
            final_summary,
            "",
            "## 3. Statutory Assessment (IPC ↔ BNS)",
            f"- **IPC Charges:** {', '.join(pred_ipc)}",
            f"- **BNS Charges:** {', '.join(bns_charges)}",
            f"- **Imprisonment Range:** `{statute_result['final_imprisonment_bucket'].upper()}` ({statute_result['imprisonment_range_str']})",
            f"- **Fine Bucket:** `{fine_bucket}`",
            f"- **Procedural:** {'Cognizable' if statute_result['cognizable'] else 'Non-Cognizable'} | "
            f"{'Bailable' if statute_result['bailable'] else 'Non-Bailable'} | {statute_result['court_tier']} Court",
            f"- **Community Service Eligible:** {statute_result['community_service']}",
            "",
            "## 4. Judicial Rationale & Uncertainty",
            judicial_rationale,
            "",
            "## 5. Counterfactual Distinction",
            counterfactual_note,
            "",
            "## 6. Top Retrieved Precedents",
            *[
                f"- **{p['title']}** ({p['decision_date']}, sim {int(p['similarity_score']*100)}%) — "
                f"BNS {', '.join(p['bns_charges'])}, Sentence `{p['sentence_bucket']}`"
                for p in retrieved_precedents
            ],
            "",
            "---",
            "*DECISION SUPPORT ONLY: Academic/research prototype under Indian Criminal Law. Not legal advice.*",
        ]

        return {
            "case_summary": final_summary,
            "judicial_rationale": judicial_rationale,
            "key_sentences": key_sentences,
            "executive_brief": executive_brief,
            "markdown_report": "\n".join(md_lines),
            "summary_mode": summary_mode,
            "summary_audit_logs": audit_logs,
        }
