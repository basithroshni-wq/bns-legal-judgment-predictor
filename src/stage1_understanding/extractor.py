import difflib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from src.core.schema import LegalIngredients
from src.stage1_understanding.llm_client import LLMProvider

_LEXICON_CACHE: Optional[Dict[str, Any]] = None
_GUARD_WORDS_CACHE: Optional[set] = None

# Lightweight irregular verb / inflection map for FIR text (safer than fuzzy matching for grammar)
_IRREGULAR_LEMMAS: Dict[str, str] = {
    "stole": "steal", "stolen": "steal", "stealing": "steal",
    "slew": "slay", "slain": "slay", "slaying": "slay",
    "burnt": "burn", "burned": "burn", "burning": "burn",
    "hung": "hang", "hanged": "hang", "hanging": "hang",
    "struck": "strike", "striking": "strike",
    "stabbed": "stab", "stabbing": "stab",
    "shot": "shoot", "shooting": "shoot",
    "choked": "choke", "choking": "choke",
    "strangulated": "strangled", "strangulating": "strangled",
    "forged": "forged", "forging": "forgery",
    "cheated": "cheated", "swindling": "swindled", "defrauding": "defrauded",
    "duping": "duped", "looting": "looted", "robbing": "robbed",
    "abducting": "abducted", "kidnapping": "kidnapped",
    "hacked": "hacked", "hacking": "hacked",
    "drowning": "drowned", "throttling": "throttled", "lynching": "lynched",
    "pilfering": "pilfered", "snatching": "snatched",
}


def load_english_guard_words(guard_path: Optional[str] = None) -> set:
    """Loads common valid English words that fuzzy matching must NOT rewrite into crime/weapon typos."""
    global _GUARD_WORDS_CACHE
    if guard_path is None and _GUARD_WORDS_CACHE is not None:
        return _GUARD_WORDS_CACHE

    if guard_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        guard_path = os.path.join(base_dir, "data", "english_guard_words.txt")

    words = set()
    if os.path.exists(guard_path):
        with open(guard_path, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower()
                if w and not w.startswith("#") and not w.endswith("_ignored"):
                    words.add(w)

    if guard_path.endswith(os.path.join("data", "english_guard_words.txt")):
        _GUARD_WORDS_CACHE = words
    return words


def _normalize_lemmas_for_matching(text: str) -> str:
    """Appends base lemmas for irregular verbs/inflections without stripping original text spans."""
    tokens = re.findall(r"[a-z]+", text.lower())
    extras = [_IRREGULAR_LEMMAS[t] for t in tokens if t in _IRREGULAR_LEMMAS]
    if not extras:
        return text
    return text + " " + " ".join(dict.fromkeys(extras))


def load_legal_lexicon(lexicon_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads the externalized Indian Criminal Law FIR lexicon JSON."""
    global _LEXICON_CACHE
    if lexicon_path is None and _LEXICON_CACHE is not None:
        return _LEXICON_CACHE

    if lexicon_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        lexicon_path = os.path.join(base_dir, "data", "legal_lexicon.json")

    with open(lexicon_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if lexicon_path.endswith(os.path.join("data", "legal_lexicon.json")):
        _LEXICON_CACHE = data
    return data


def _extract_snippet(text: str, start: int, end: int, pad: int = 28) -> str:
    """Returns a clean verbatim window from the original FIR around [start:end]."""
    left = max(0, start - pad)
    right = min(len(text), end + pad)
    snippet = text[left:right].strip().replace("\n", " ")
    return re.sub(r"\s+", " ", snippet)


def _is_negated_before(text_lower: str, match_start: int, window_chars: int = 28) -> bool:
    """Checks for local negation cues immediately preceding a matched token."""
    prefix = text_lower[max(0, match_start - window_chars):match_start]
    return bool(re.search(r"\b(no|not|never|without|neither|nor|did not|didn't|failed to|escaped)\s+(?:\w+\s+){0,2}$", prefix))


def find_lexicon_match(
    text: str,
    terms: List[str],
    enable_fuzzy: bool = True,
    check_negation: bool = True,
    fuzzy_cutoff: float = 0.82,
) -> Optional[Tuple[str, str, float]]:
    """
    Matches any term from `terms` inside `text` using:
    1. Exact word-boundary / phrase match (confidence 0.95)
    2. Prefix match for stems ending in word root (confidence 0.90)
    3. Fuzzy single-token match for typos on words len >= 5 (confidence 0.75)

    Returns (matched_term, verbatim_snippet, confidence) or None.
    """
    text_lower = text.lower()

    # Pass 1: exact phrase / boundary match (longer phrases first for specificity)
    for term in sorted(terms, key=len, reverse=True):
        t = term.lower().strip()
        if not t:
            continue
        # If short stem (no spaces, e.g. 'fractur', 'disfigur', 'premeditat'), allow suffix letters
        if " " not in t and len(t) >= 6 and t[-1] in "rtlnxyg":
            pattern = rf"\b{re.escape(t)}[a-z]*\b"
        else:
            pattern = rf"\b{re.escape(t)}\b"
        for m in re.finditer(pattern, text_lower):
            if check_negation and _is_negated_before(text_lower, m.start()):
                continue
            return t, _extract_snippet(text, m.start(), m.end()), 0.95

    # Pass 2: fuzzy matching for single-word typos (e.g. 'pistal', 'kerosine', 'fractur')
    # Skip words present in the valid English guard list so 'postal' != 'pistol'.
    if enable_fuzzy:
        single_terms = [t.lower().strip() for t in terms if " " not in t and len(t.strip()) >= 5]
        term_set = set(single_terms)
        guard_words = load_english_guard_words()
        if single_terms:
            for m in re.finditer(r"\b[a-z]{5,}\b", text_lower):
                word = m.group(0)
                if word in guard_words and word not in term_set:
                    continue
                if check_negation and _is_negated_before(text_lower, m.start()):
                    continue
                for term in single_terms:
                    if abs(len(word) - len(term)) > 2:
                        continue
                    if word[0] != term[0]:
                        continue
                    ratio = difflib.SequenceMatcher(None, word, term).ratio()
                    if ratio >= fuzzy_cutoff:
                        return term, _extract_snippet(text, m.start(), m.end()), round(0.75 * ratio, 3)

    return None


class IngredientExtractor:
    """
    Stage 1 Component: Extracts structured legal ingredients from raw FIR / chargesheet text
    using an open-weight LLM with strict JSON schema coercion and verbatim evidence spans,
    or an upgraded offline lexicon + fuzzy + negation fallback engine.
    """

    def __init__(self, llm_callable=None, lexicon_path: Optional[str] = None, merge_strategy: str = "hybrid"):
        self.llm_callable = llm_callable
        self.merge_strategy = merge_strategy if merge_strategy in {"hybrid", "llm_only"} else "hybrid"
        self.lexicon = load_legal_lexicon(lexicon_path)
        self.last_source: str = "rule_based_offline"
        self.last_error: Optional[str] = None

    @staticmethod
    def _is_non_verbatim_span(span: Any) -> bool:
        """Detects when a small LLM echoed a field value/enum instead of copying a FIR quote."""
        if not isinstance(span, str):
            return True
        s = span.strip().lower()
        if not s or s in {"true", "false", "none", "null", "n/a", "unknown"}:
            return True
        if re.fullmatch(r"\d+(?:\.\d+)?", s):
            return True
        if re.fullmatch(r"[a-z]+(?:_[a-z]+)+", s):
            # e.g., 'fatal_brain_damage', 'bone_fracture_grievous', 'minor_superficial'
            return True
        return False

    def _merge_lexicon_and_llm(self, lex_ing: LegalIngredients, llm_ing: LegalIngredients) -> LegalIngredients:
        """
        Deterministically merges high-precision offline lexicon extraction with open-weight LLM
        extraction so each covers the other's blind spots:
          - LLM fills proper-name gender, novel weapons, and unseen facts.
          - Lexicon protects transliterated weapons ('farsa'), Indian currency math ('50 lakh'),
            actor counts ('mob'/'gang'/'A1,A2'), negation/survival flags, and multi-label offence_tags.
        """
        # 1. Weapon: keep lexicon canonical match over LLM 'other'/'none'; adopt LLM when lexicon is 'none'
        if lex_ing.weapon_type not in {"none", "other"}:
            w_type, w_cat, w_raw = lex_ing.weapon_type, lex_ing.weapon_category, lex_ing.weapon_raw
        elif llm_ing.weapon_type != "none":
            w_type, w_cat, w_raw = llm_ing.weapon_type, llm_ing.weapon_category, llm_ing.weapon_raw
        else:
            w_type, w_cat, w_raw = "none", "none", None

        # 2. Death & Injury: prefer lexicon when exact/negation match exists; keep LLM when lexicon is 'none'
        if lex_ing.extraction_confidence.get("death_caused", 0.0) >= 0.90:
            death_caused = lex_ing.death_caused
        else:
            death_caused = llm_ing.death_caused

        if lex_ing.injury_severity != "none" and (
            lex_ing.death_caused == death_caused
            and lex_ing.extraction_confidence.get("injury_severity", 0.0) >= 0.80
        ):
            inj_sev, inj_raw = lex_ing.injury_severity, lex_ing.injury_raw
        elif llm_ing.injury_severity != "none" and (
            ("fatal" in llm_ing.injury_severity) == death_caused or not death_caused and "fatal" not in llm_ing.injury_severity
        ):
            inj_sev, inj_raw = llm_ing.injury_severity, llm_ing.injury_raw
        else:
            inj_sev, inj_raw = lex_ing.injury_severity, lex_ing.injury_raw

        # 3. Intent: prefer lexicon high-confidence negative/positive cues (sudden quarrel, rash driving, ambush)
        if lex_ing.extraction_confidence.get("intent_premeditated", 0.0) >= 0.90:
            intent_premeditated = lex_ing.intent_premeditated
        elif llm_ing.intent_premeditated != lex_ing.intent_premeditated and lex_ing.extraction_confidence.get("intent_premeditated", 0.0) < 0.70:
            intent_premeditated = llm_ing.intent_premeditated
        else:
            intent_premeditated = lex_ing.intent_premeditated

        # 4. Victim gender & age: LLM excels at proper names ('Ajay Verma', 'Ananya')
        victim_gender = lex_ing.victim_gender if lex_ing.victim_gender != "unknown" else llm_ing.victim_gender
        victim_age = lex_ing.victim_age if lex_ing.victim_age is not None else llm_ing.victim_age

        # 5. Numeric counts & Indian currency math
        num_accused = lex_ing.num_accused if lex_ing.num_accused > 1 else max(lex_ing.num_accused, llm_ing.num_accused)
        prior_convictions = max(lex_ing.prior_convictions, llm_ing.prior_convictions)
        delay_days = lex_ing.delay_days if lex_ing.delay_days > 0 else llm_ing.delay_days
        property_value = lex_ing.property_value if lex_ing.property_value > 0 else llm_ing.property_value
        plea_entered = "guilty" if (lex_ing.plea_entered == "guilty" or llm_ing.plea_entered == "guilty") else "not_guilty"

        # 6. Multi-label offence tags: union for maximum recall
        merged_tags = list(lex_ing.offence_tags)
        for t in llm_ing.offence_tags:
            if t not in merged_tags:
                merged_tags.append(t)
        intoxicated = lex_ing.intoxicated or llm_ing.intoxicated or ("intoxication" in merged_tags)
        if intoxicated and "intoxication" not in merged_tags:
            merged_tags.append("intoxication")

        # 7. Evidence spans: prefer verbatim lexicon spans over non-verbatim LLM echoes
        merged_spans = dict(lex_ing.evidence_spans)
        for k, v in llm_ing.evidence_spans.items():
            if not self._is_non_verbatim_span(v):
                if k not in merged_spans:
                    merged_spans[k] = v

        merged_conf = dict(lex_ing.extraction_confidence)
        merged_conf["fusion_mode"] = 1.0

        return LegalIngredients(
            weapon_type=w_type,
            weapon_category=w_cat,
            weapon_raw=w_raw,
            injury_severity=inj_sev,
            injury_raw=inj_raw,
            death_caused=death_caused,
            victim_age=victim_age,
            victim_gender=victim_gender,
            intent_premeditated=intent_premeditated,
            num_accused=num_accused,
            prior_convictions=prior_convictions,
            plea_entered=plea_entered,
            delay_days=delay_days,
            property_value=property_value,
            intoxicated=intoxicated,
            offence_tags=merged_tags,
            evidence_spans=merged_spans,
            extraction_confidence=merged_conf,
        )

    @staticmethod
    def _coerce_bool(val: Any, default: bool = False) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            v = val.strip().lower()
            if v in {"true", "yes", "1", "y"}:
                return True
            if v in {"false", "no", "0", "n", "none", "null", ""}:
                return False
        return default

    @staticmethod
    def _coerce_int(val: Any, default: Optional[int] = 0, min_val: Optional[int] = None) -> Optional[int]:
        if val is None:
            return default
        if isinstance(val, bool):
            res = int(val)
        elif isinstance(val, (int, float)):
            res = int(val)
        elif isinstance(val, str):
            m = re.search(r"-?\d+", val)
            if not m:
                return default
            res = int(m.group(0))
        else:
            return default

        if min_val is not None and res < min_val:
            return min_val
        return res

    @staticmethod
    def _coerce_float(val: Any, default: float = 0.0) -> float:
        if val is None:
            return default
        if isinstance(val, (int, float)):
            return max(0.0, float(val))
        if isinstance(val, str):
            cleaned = val.replace(",", "")
            m = re.search(r"\d+(?:\.\d+)?", cleaned)
            if m:
                return max(0.0, float(m.group(0)))
        return default

    def _resolve_weapon(self, val: Any, raw_override: Optional[Any] = None) -> Tuple[str, str, Optional[str]]:
        """Maps any weapon description to (weapon_type, weapon_category, weapon_raw) without erasing unknown items."""
        weapons_lex = self.lexicon.get("weapons", {})
        weapon_raw = str(raw_override).strip() if raw_override and str(raw_override).strip().lower() not in {"none", "null"} else None

        if not val or not isinstance(val, str):
            if weapon_raw:
                val = weapon_raw
            else:
                return "none", "none", None

        v = val.strip().lower()
        if v in {"none", "null", "n/a", "unarmed", "no weapon"}:
            return "none", "none", None

        if weapon_raw is None:
            weapon_raw = val.strip()

        if v in weapons_lex:
            return v, weapons_lex[v].get("category", "other"), weapon_raw

        # Prefer primary assault weapons before motor_vehicle; firearm_pistol before kerosene_fire so 'opened fire' != arson
        priority = [
            "acid", "poison_toxic", "firearm_pistol", "sharp_axe",
            "sharp_sword_dagger", "knife", "ligature", "iron_rod",
            "blunt_heavy", "wooden_lathi", "kerosene_fire",
        ]
        ordered_keys = [k for k in priority if k in weapons_lex] + [
            k for k in weapons_lex.keys() if k not in priority and k != "motor_vehicle"
        ] + (["motor_vehicle"] if "motor_vehicle" in weapons_lex else [])
        for canon_key in ordered_keys:
            spec = weapons_lex[canon_key]
            match = find_lexicon_match(v, spec.get("terms", []), enable_fuzzy=True, check_negation=False, fuzzy_cutoff=0.82)
            if match:
                return canon_key, spec.get("category", "other"), weapon_raw

        # Preserve unknown weapon instead of collapsing to 'none'
        return "other", "other", weapon_raw

    @staticmethod
    def _normalize_weapon(val: Any) -> str:
        """Backward-compatible helper returning canonical weapon_type string."""
        extractor = IngredientExtractor()
        w_type, _, _ = extractor._resolve_weapon(val)
        return w_type

    def _resolve_injury(self, val: Any, death_caused: bool, raw_override: Optional[Any] = None) -> Tuple[str, Optional[str]]:
        """Maps any injury description to (injury_severity, injury_raw)."""
        injury_raw = str(raw_override).strip() if raw_override and str(raw_override).strip().lower() not in {"none", "null"} else None
        if not val or not isinstance(val, str):
            return ("fatal_trauma" if death_caused else "none"), injury_raw

        v = val.strip().lower()
        if v in {"none", "null", "n/a"}:
            return ("fatal_trauma" if death_caused else "none"), injury_raw

        if injury_raw is None:
            injury_raw = val.strip()

        canonical = {
            "fatal_brain_damage", "fatal_burns", "fatal_gunshot", "fatal_asphyxia",
            "fatal_poisoning", "fatal_trauma", "bone_fracture_grievous",
            "critical_penetrating", "burn_nonfatal", "minor_superficial", "none",
        }
        if v in canonical:
            return v, injury_raw

        subtypes = self.lexicon.get("injury_subtypes", {})
        if death_caused:
            for key in ["fatal_burns", "fatal_poisoning", "fatal_asphyxia", "fatal_gunshot", "fatal_brain_damage"]:
                if find_lexicon_match(v, subtypes.get(key, []), enable_fuzzy=True, check_negation=False):
                    return key, injury_raw
            return "fatal_trauma", injury_raw

        for key in ["bone_fracture_grievous", "burn_nonfatal", "critical_penetrating", "minor_superficial"]:
            if find_lexicon_match(v, subtypes.get(key, []), enable_fuzzy=True, check_negation=False):
                return key, injury_raw

        return "none", injury_raw

    @staticmethod
    def _normalize_injury(val: Any, death_caused: bool) -> str:
        """Backward-compatible helper returning canonical injury_severity string."""
        extractor = IngredientExtractor()
        inj, _ = extractor._resolve_injury(val, death_caused)
        return inj

    def _sanitize_offence_tags(self, raw_tags: Any) -> List[str]:
        valid_tags = set(self.lexicon.get("offence_tags", {}).keys())
        if not raw_tags:
            return []
        if isinstance(raw_tags, str):
            raw_tags = [t.strip() for t in raw_tags.split(",")]
        if not isinstance(raw_tags, list):
            return []
        cleaned = []
        for t in raw_tags:
            key = str(t).strip().lower().replace(" ", "_")
            if key in valid_tags and key not in cleaned:
                cleaned.append(key)
        return cleaned

    def _sanitize_llm_dict(self, raw_json: Dict[str, Any]) -> LegalIngredients:
        """Coerces messy LLM JSON types into strict LegalIngredients without raising ValidationError."""
        death = self._coerce_bool(raw_json.get("death_caused"), default=False)
        gender_raw = str(raw_json.get("victim_gender") or "unknown").strip().lower()
        gender = gender_raw if gender_raw in {"male", "female", "other", "unknown"} else "unknown"

        plea_raw = str(raw_json.get("plea_entered") or "not_guilty").strip().lower()
        plea = "guilty" if "guilty" in plea_raw and "not" not in plea_raw else "not_guilty"

        w_type, w_cat, w_raw = self._resolve_weapon(raw_json.get("weapon_type"), raw_json.get("weapon_raw"))
        if raw_json.get("weapon_category") and w_cat == "other":
            cand_cat = str(raw_json["weapon_category"]).strip().lower()
            if cand_cat in {"sharp", "firearm", "blunt", "vehicle", "chemical", "fire", "ligature", "other", "none"}:
                w_cat = cand_cat

        inj_sev, inj_raw = self._resolve_injury(raw_json.get("injury_severity"), death, raw_json.get("injury_raw"))
        tags = self._sanitize_offence_tags(raw_json.get("offence_tags"))
        intox = self._coerce_bool(raw_json.get("intoxicated"), default=("intoxication" in tags))
        if intox and "intoxication" not in tags:
            tags.append("intoxication")

        raw_spans = raw_json.get("evidence_spans")
        spans: Dict[str, str] = {}
        if isinstance(raw_spans, dict):
            for k, v in raw_spans.items():
                if v is not None and str(v).strip():
                    spans[str(k)] = str(v).strip()

        return LegalIngredients(
            weapon_type=w_type,
            weapon_category=w_cat,
            weapon_raw=w_raw,
            injury_severity=inj_sev,
            injury_raw=inj_raw,
            death_caused=death,
            victim_age=self._coerce_int(raw_json.get("victim_age"), default=None, min_val=0),
            victim_gender=gender,
            intent_premeditated=self._coerce_bool(raw_json.get("intent_premeditated"), default=False),
            num_accused=self._coerce_int(raw_json.get("num_accused"), default=1, min_val=1) or 1,
            prior_convictions=self._coerce_int(raw_json.get("prior_convictions"), default=0, min_val=0) or 0,
            plea_entered=plea,
            delay_days=self._coerce_int(raw_json.get("delay_days"), default=0, min_val=0) or 0,
            property_value=self._coerce_float(raw_json.get("property_value"), default=0.0),
            intoxicated=intox,
            offence_tags=tags,
            evidence_spans=spans,
            extraction_confidence={"source_llm": 0.90},
        )

    def extract(self, fir_text: str) -> LegalIngredients:
        """
        Extracts structured crime attributes from raw FIR narrative.
        In `hybrid` mode (default when an LLM is attached), fuses offline lexicon extraction
        with the LLM output. Falls back gracefully to offline lexicon if the LLM fails.
        """
        self.last_error = None
        if self.llm_callable:
            try:
                raw_json = self.llm_callable(fir_text)
                if isinstance(raw_json, str):
                    raw_json = LLMProvider.extract_json_from_text(raw_json)
                if isinstance(raw_json, dict) and raw_json:
                    llm_ing = self._sanitize_llm_dict(raw_json)
                    if self.merge_strategy == "hybrid":
                        lex_ing = self._rule_based_extract(fir_text)
                        self.last_source = "hybrid_llm_lexicon"
                        return self._merge_lexicon_and_llm(lex_ing, llm_ing)
                    self.last_source = "llm"
                    return llm_ing
                self.last_error = "LLM returned empty or unparseable JSON; used offline lexicon fallback."
            except Exception as e:
                self.last_error = f"LLM extraction failed ({e}); used offline lexicon fallback."
                print(f"[Extractor Warning] {self.last_error}")

        self.last_source = "rule_based_offline"
        return self._rule_based_extract(fir_text)

    @staticmethod
    def _extract_property_value(text_lower: str) -> Tuple[float, Optional[str]]:
        """Parses Indian currency mentions: lakhs, crores, thousands, Rs., ₹, k, comma-grouped values."""
        # 1. Word-unit formats (e.g. "35 lakh", "1.5 crore", "20 thousand", "15,000 rupees")
        m = re.search(r"(?:rs\.?|inr|₹)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakh|lakhs|lac|crore|crores|cr|thousand|k|rupees|inr)\b", text_lower)
        if m:
            amount = float(m.group(1).replace(",", ""))
            unit = m.group(2)
            if unit in {"lakh", "lakhs", "lac"}:
                return amount * 100000.0, m.group(0).strip()
            if unit in {"crore", "crores", "cr"}:
                return amount * 10000000.0, m.group(0).strip()
            if unit in {"thousand", "k"}:
                return amount * 1000.0, m.group(0).strip()
            return amount, m.group(0).strip()

        # 2. Prefixed currency symbol/abbreviation (e.g. "Rs. 45,000/-", "₹1,20,000", "INR 50000")
        m2 = re.search(r"(?:rs\.?|inr|₹)\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?:\s*/-)?", text_lower)
        if m2:
            amount = float(m2.group(1).replace(",", ""))
            return amount, m2.group(0).strip()

        return 0.0, None

    def _rule_based_extract(self, text: str) -> LegalIngredients:
        text_lower = text.lower()
        spans: Dict[str, str] = {}
        confidences: Dict[str, float] = {}

        # 1. Death caused (strip non-fatal threat/intent phrases so 'death threat' does not trigger death_caused)
        death_negated = any(neg in text_lower for neg in [
            "did not die", "didn't die", "never died", "not dead", "not fatal",
            "non-fatal", "survived", "saved the victim", "saved his life",
            "saved her life", "no death", "failed to kill", "out of danger",
            "nobody died", "no one died", "nobody was killed", "no one was killed",
            "nobody was injured or killed", "nobody was hurt", "no shots were fired",
            "no casualty", "no casualties", "without killing anyone",
        ])
        death_scrubbed = re.sub(
            r"\b(?:death\s+threats?|life\s+threats?|threat(?:s|ened)?\s+(?:him|her|them|to)?\s*(?:with\s+)?(?:kill|murder|death|shoot\b[^.]{0,30}\bdead)|"
            r"intent\s+to\s+kill|attempt(?:ed|ing)?\s+to\s+(?:kill|murder)|fear\s+of\s+death|without\s+death|"
            r"executed\s+(?:a|the|an)\s+(?:sale|deed|contract|will|agreement|bond|document|order|plan|cheque)|"
            r"fired\s+from\s+(?:the|his|her|their)\s+(?:job|work|office|company|post))\b",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        death_match = find_lexicon_match(death_scrubbed, self.lexicon.get("death_indicators", []), enable_fuzzy=True, check_negation=True)
        if not death_match:
            death_match = find_lexicon_match(_normalize_lemmas_for_matching(death_scrubbed), self.lexicon.get("death_indicators", []), enable_fuzzy=False, check_negation=False)
        death_caused = bool(death_match) and not death_negated
        if death_caused and death_match:
            spans["death_caused"] = death_match[1]
            confidences["death_caused"] = death_match[2]
        elif death_negated:
            confidences["death_caused"] = 0.90

        # 2. Weapon detection (check explicit 'no weapon' cues first; prioritize assault weapons over vehicles)
        no_weapon = bool(re.search(r"\b(no weapon|without (?:any )?weapon|unarmed|empty[- ]handed)\b", text_lower))
        weapon = "none"
        weapon_cat = "none"
        weapon_raw: Optional[str] = None
        if not no_weapon:
            weapons_lex = self.lexicon.get("weapons", {})
            priority = [
                "acid", "poison_toxic", "firearm_pistol", "sharp_axe",
                "sharp_sword_dagger", "knife", "ligature", "iron_rod",
                "blunt_heavy", "wooden_lathi", "kerosene_fire",
            ]
            ordered_keys = [k for k in priority if k in weapons_lex] + [
                k for k in weapons_lex.keys() if k not in priority and k != "motor_vehicle"
            ] + (["motor_vehicle"] if "motor_vehicle" in weapons_lex else [])
            best_match: Optional[Tuple[str, str, str, str, float]] = None
            for canon_key in ordered_keys:
                spec = weapons_lex[canon_key]
                if canon_key == "kerosene_fire":
                    weapon_text = re.sub(r"\b(?:opened|open|return(?:ed)?|cross)\s+fire\b|\bpetrol\s+(?:pump|station)\b", " ", text, flags=re.IGNORECASE)
                else:
                    weapon_text = text
                hit = find_lexicon_match(weapon_text, spec.get("terms", []), enable_fuzzy=True, check_negation=True)
                if hit:
                    term, snippet, conf = hit
                    if canon_key != "motor_vehicle" and conf >= 0.90:
                        best_match = (canon_key, spec.get("category", "other"), term, snippet, conf)
                        break
                    if best_match is None or (best_match[0] == "motor_vehicle" and canon_key != "motor_vehicle") or conf > best_match[4]:
                        best_match = (canon_key, spec.get("category", "other"), term, snippet, conf)
            if best_match:
                weapon, weapon_cat, weapon_raw, snippet, conf = best_match
                spans["weapon_type"] = snippet
                confidences["weapon_type"] = conf

        # 3. Injury severity
        injury = "none"
        injury_raw: Optional[str] = None
        no_injury = bool(re.search(r"\b(no physical injury|no injury|unhurt|unharmed|no hurt)\b", text_lower))
        subtypes = self.lexicon.get("injury_subtypes", {})
        if not no_injury:
            if death_caused:
                for key in ["fatal_burns", "fatal_poisoning", "fatal_asphyxia", "fatal_gunshot", "fatal_brain_damage"]:
                    hit = find_lexicon_match(text, subtypes.get(key, []), enable_fuzzy=True, check_negation=False)
                    if hit:
                        injury, injury_raw = key, hit[0]
                        spans["injury_severity"] = hit[1]
                        confidences["injury_severity"] = hit[2]
                        break
                if injury == "none":
                    injury = "fatal_trauma"
                    injury_raw = "fatal trauma"
                    confidences["injury_severity"] = 0.80
            else:
                for key in ["bone_fracture_grievous", "burn_nonfatal", "critical_penetrating", "minor_superficial"]:
                    hit = find_lexicon_match(text, subtypes.get(key, []), enable_fuzzy=True, check_negation=True)
                    if hit:
                        injury, injury_raw = key, hit[0]
                        spans["injury_severity"] = hit[1]
                        confidences["injury_severity"] = hit[2]
                        break

        # 4. Intent / Premeditation (negative cues override positive cues)
        prem_lex = self.lexicon.get("premeditation_cues", {})
        neg_prem = find_lexicon_match(text, prem_lex.get("negative", []), enable_fuzzy=False, check_negation=False)
        pos_prem = find_lexicon_match(text, prem_lex.get("positive", []), enable_fuzzy=True, check_negation=True)
        premeditated = False
        if neg_prem:
            premeditated = False
            spans["intent_premeditated"] = neg_prem[1]
            confidences["intent_premeditated"] = neg_prem[2]
        elif pos_prem:
            premeditated = True
            spans["intent_premeditated"] = pos_prem[1]
            confidences["intent_premeditated"] = pos_prem[2]
        elif weapon in {"sharp_axe", "firearm_pistol", "sharp_sword_dagger", "poison_toxic"} and death_caused:
            premeditated = True
            confidences["intent_premeditated"] = 0.70

        # 5. Number of accused (require actor nouns adjacent to number words to avoid matching 'three hours' / 'four years')
        num_accused = 1
        num_words = self.lexicon.get("number_words", {})
        actor_nouns = (
            r"(?:accused|persons?|assailants?|men|miscreants?|youths?|culprits?|attackers?|"
            r"associates?|relatives?|boys?|in-laws?|people|individuals?|robbers?|dacoits?|"
            r"members?|brokers?|directors?|villagers?|accomplices?)"
        )
        actor_adj = r"(?:(?:armed|masked|unidentified|unknown|real\s+estate)\s+){0,2}"
        mob_of = re.search(r"\b(?:mob|gang)\s+of\s+([0-9]+|[a-z]+)\b", text_lower)
        num_match = re.search(rf"\b([0-9]+)\s+{actor_adj}{actor_nouns}\b", text_lower)
        if mob_of:
            raw_c = mob_of.group(1)
            if raw_c.isdigit():
                num_accused = max(1, int(raw_c))
            elif raw_c in num_words:
                num_accused = max(1, int(num_words[raw_c]))
            else:
                num_accused = 6 if "mob" in mob_of.group(0) else 5
        elif num_match:
            num_accused = max(1, int(num_match.group(1)))
        else:
            id_matches = re.findall(r"\ba-?[0-9]+\b", text_lower)
            if len(set(id_matches)) >= 2:
                num_accused = len(set(id_matches))
            else:
                if re.search(r"\b(mob|gang)\b", text_lower):
                    num_accused = 6 if "mob" in text_lower else 5
                else:
                    for word, count in sorted(num_words.items(), key=lambda kv: -kv[1]):
                        if word in {"mob", "gang", "group"}:
                            continue
                        if re.search(rf"\b{re.escape(word)}\s+{actor_adj}{actor_nouns}\b", text_lower):
                            num_accused = count
                            break

        # 6. Victim gender & age
        gender = "unknown"
        gender_lex = self.lexicon.get("gender_terms", {})
        if find_lexicon_match(text_lower, gender_lex.get("female", []), enable_fuzzy=False, check_negation=False):
            gender = "female"
        elif find_lexicon_match(text_lower, gender_lex.get("male", []), enable_fuzzy=False, check_negation=False):
            gender = "male"

        age = None
        age_match = re.search(r"\b([0-9]{1,2})\s*[- ]?years?\s*[- ]?old\b|\baged?\s*(?:about\s*)?([0-9]{1,2})\b", text_lower)
        if age_match:
            age = int(age_match.group(1) or age_match.group(2))

        # 7. Property value
        prop_val, prop_span = self._extract_property_value(text_lower)
        if prop_span:
            spans["property_value"] = prop_span

        # 8. Offence tags & intoxication (use lemma-augmented view for irregular verbs like 'stolen'/'swindling')
        offence_tags: List[str] = []
        tag_snippets: List[str] = []
        lemma_text = _normalize_lemmas_for_matching(text)
        for tag, terms in self.lexicon.get("offence_tags", {}).items():
            hit = find_lexicon_match(lemma_text, terms, enable_fuzzy=True, check_negation=True)
            if hit:
                offence_tags.append(tag)
                tag_snippets.append(f"{tag}:{hit[0]}")
        if tag_snippets:
            spans["offence_tags"] = ", ".join(tag_snippets[:5])
        intoxicated = "intoxication" in offence_tags

        # 9. Plea & prior record
        plea_terms = self.lexicon.get("plea_terms", {}).get("guilty", [])
        plea = "guilty" if find_lexicon_match(text, plea_terms, enable_fuzzy=False, check_negation=True) else "not_guilty"

        prior_terms = self.lexicon.get("prior_record_terms", [])
        prior_conv = 1 if find_lexicon_match(text, prior_terms, enable_fuzzy=False, check_negation=True) else 0

        # 10. Delay in reporting
        delay = 0
        delay_match = re.search(r"\b([0-9]+)\s*days?\s*(?:of\s+)?delay\b|\bdelayed?\s+(?:by\s+)?([0-9]+)\s*days?\b", text_lower)
        if delay_match:
            delay = int(delay_match.group(1) or delay_match.group(2))

        return LegalIngredients(
            weapon_type=weapon,
            weapon_category=weapon_cat,
            weapon_raw=weapon_raw,
            injury_severity=injury,
            injury_raw=injury_raw,
            death_caused=death_caused,
            victim_age=age,
            victim_gender=gender,
            intent_premeditated=premeditated,
            num_accused=num_accused,
            prior_convictions=prior_conv,
            plea_entered=plea,
            delay_days=delay,
            property_value=prop_val,
            intoxicated=intoxicated,
            offence_tags=offence_tags,
            evidence_spans=spans,
            extraction_confidence=confidences,
        )
