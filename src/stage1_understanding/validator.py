import difflib
import re
from typing import List, Tuple
from src.core.schema import LegalIngredients
from src.stage1_understanding.extractor import find_lexicon_match, load_legal_lexicon


class FactValidator:
    """
    Stage 1 Supporting Component: Two-tier grounding validator that verifies extracted
    ingredients against the source FIR text:
      1. Span Verification (Primary): Checks verbatim/fuzzy evidence_spans from LLM outputs.
      2. Lexicon + Negation Verification (Fallback): Uses the externalized legal lexicon
         with explicit survival/no-weapon/sudden-quarrel negation checks.
    """

    def __init__(self, span_fuzzy_threshold: float = 0.80):
        self.span_fuzzy_threshold = span_fuzzy_threshold
        self.lexicon = load_legal_lexicon()
        self.last_grounding_stats = {"verified": 0, "ungrounded": 0, "skipped_non_verbatim": 0}

    def _span_grounded(self, fir_text: str, span: str) -> bool:
        """Verifies a quoted span actually appears in the FIR text (substring or fuzzy window)."""
        norm_text = re.sub(r"\s+", " ", fir_text.lower()).strip()
        norm_span = re.sub(r"\s+", " ", span.lower()).strip()
        if not norm_span:
            return False
        if norm_span in norm_text:
            return True
        span_len = len(norm_span)
        if span_len < 6:
            return False
        # Sliding fuzzy check using token windows for slight OCR/LLM punctuation variance
        text_tokens = norm_text.split()
        span_tokens = norm_span.split()
        win = len(span_tokens)
        if win == 0 or win > len(text_tokens):
            return difflib.SequenceMatcher(None, norm_span, norm_text).ratio() >= self.span_fuzzy_threshold
        for i in range(len(text_tokens) - win + 1):
            candidate = " ".join(text_tokens[i:i + win])
            if difflib.SequenceMatcher(None, norm_span, candidate).ratio() >= self.span_fuzzy_threshold:
                return True
        return False

    def validate(self, fir_text: str, ingredients: LegalIngredients) -> Tuple[LegalIngredients, List[str]]:
        """
        Verifies that extracted factors are substantiated by the source text.
        Returns the sanitized LegalIngredients object and a list of validation audit logs.
        """
        audit_logs: List[str] = []
        sanitized = ingredients.model_copy(deep=True)
        text_lower = fir_text.lower()
        spans = sanitized.evidence_spans or {}

        # 1. Verify death_caused
        if sanitized.death_caused:
            death_span = spans.get("death_caused")
            death_negated = any(neg in text_lower for neg in [
                "did not die", "didn't die", "never died", "not dead", "not fatal",
                "survived", "saved the victim", "saved his life", "saved her life",
                "no death", "failed to kill", "out of danger",
            ])
            if death_negated:
                sanitized.death_caused = False
                audit_logs.append("LEGAL_CORRECTION: Source FIR indicates victim survived / did not die. Set 'death_caused' to False.")
            elif death_span:
                if not self._span_grounded(fir_text, death_span):
                    # Check lexicon fallback before rejecting
                    if not find_lexicon_match(fir_text, self.lexicon.get("death_indicators", []), enable_fuzzy=True, check_negation=True):
                        sanitized.death_caused = False
                        audit_logs.append(
                            f"HAL_CORRECTION: Quoted death span '{death_span}' was not found in source FIR and no death cues exist. Set to False."
                        )
            else:
                death_scrubbed = re.sub(
                    r"\b(?:death\s+threats?|life\s+threats?|threat(?:s|ened)?\s+(?:him|her|them|to)?\s*(?:with\s+)?(?:kill|murder|death)|"
                    r"intent\s+to\s+kill|attempt(?:ed|ing)?\s+to\s+(?:kill|murder)|fear\s+of\s+death|without\s+death)\b",
                    " ",
                    fir_text,
                    flags=re.IGNORECASE,
                )
                if not find_lexicon_match(death_scrubbed, self.lexicon.get("death_indicators", []), enable_fuzzy=True, check_negation=True):
                    sanitized.death_caused = False
                    audit_logs.append("HAL_CORRECTION: 'death_caused' was True but no death tokens found in source FIR. Set to False.")

        # 2. Verify weapon_type (span-first, then lexicon + raw phrase check)
        if sanitized.weapon_type not in {"none", "other"}:
            weapon_span = spans.get("weapon_type")
            if weapon_span and self._span_grounded(fir_text, weapon_span):
                pass  # Grounded by verbatim quote from source FIR
            else:
                spec = self.lexicon.get("weapons", {}).get(sanitized.weapon_type, {})
                terms = spec.get("terms", [sanitized.weapon_type])
                raw_check = sanitized.weapon_raw.lower() in text_lower if sanitized.weapon_raw else False
                lex_hit = find_lexicon_match(fir_text, terms, enable_fuzzy=True, check_negation=True)
                if not lex_hit and not raw_check:
                    if weapon_span:
                        audit_logs.append(
                            f"HAL_WARNING: Quoted weapon span '{weapon_span}' for '{sanitized.weapon_type}' not grounded in source FIR."
                        )
                    else:
                        audit_logs.append(
                            f"HAL_WARNING: Extracted weapon '{sanitized.weapon_type}' has weak lexical presence in source text."
                        )

        # 3. Verify premeditation consistency
        neg_prem = find_lexicon_match(
            fir_text, self.lexicon.get("premeditation_cues", {}).get("negative", []),
            enable_fuzzy=False, check_negation=False,
        )
        if neg_prem and sanitized.intent_premeditated:
            # Only override for unambiguous sudden/unplanned phrases
            if any(p in text_lower for p in ["sudden quarrel", "heat of passion", "without premeditation", "accidental", "sudden fight"]):
                sanitized.intent_premeditated = False
                audit_logs.append(
                    f"LEGAL_CORRECTION: Source explicitly mentions '{neg_prem[0]}'. Overrode premeditation to False."
                )

        # 4. Verify evidence span integrity for remaining quoted LLM spans
        verified_cnt = 0
        ungrounded_cnt = 0
        skipped_cnt = 0
        for field, span in list(spans.items()):
            if field == "offence_tags":
                continue
            s_clean = str(span or "").strip().lower()
            if not s_clean or s_clean in {"true", "false", "none", "null"} or re.fullmatch(r"\d+(?:\.\d+)?", s_clean) or re.fullmatch(r"[a-z]+(?:_[a-z]+)+", s_clean):
                skipped_cnt += 1
                continue
            if self._span_grounded(fir_text, span):
                verified_cnt += 1
            else:
                ungrounded_cnt += 1
                if field not in {"death_caused", "weapon_type"}:
                    audit_logs.append(f"SPAN_WARNING: Evidence span for '{field}' ('{span}') could not be verified verbatim in source FIR.")

        self.last_grounding_stats = {
            "verified": verified_cnt,
            "ungrounded": ungrounded_cnt,
            "skipped_non_verbatim": skipped_cnt,
        }
        return sanitized, audit_logs
