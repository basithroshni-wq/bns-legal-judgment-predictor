import re
import json
from typing import Optional, Dict, Any
from src.core.schema import LegalIngredients
from src.stage1_understanding.llm_client import LLMProvider


class IngredientExtractor:
    """
    Stage 1 Component: Extracts structured legal ingredients from raw FIR / chargesheet text
    using an open-weight LLM with strict JSON schema coercion, or a deterministic legal
    rule-based fallback.
    """

    def __init__(self, llm_callable=None):
        self.llm_callable = llm_callable
        self.last_source: str = "rule_based_offline"
        self.last_error: Optional[str] = None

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

    @staticmethod
    def _normalize_weapon(val: Any) -> str:
        if not val or not isinstance(val, str):
            return "none"
        v = val.strip().lower()
        canonical = {
            "sharp_axe", "sharp_sword_dagger", "knife", "firearm_pistol",
            "wooden_lathi", "iron_rod", "motor_vehicle", "acid", "kerosene_fire", "none",
        }
        if v in canonical:
            return v
        if any(k in v for k in ["axe", "hatchet", "kulhari"]):
            return "sharp_axe"
        if any(k in v for k in ["sword", "talwar", "dagger", "machete"]):
            return "sharp_sword_dagger"
        if any(k in v for k in ["knife", "blade"]):
            return "knife"
        if any(k in v for k in ["pistol", "gun", "firearm", "revolver", "rifle", "bullet"]):
            return "firearm_pistol"
        if any(k in v for k in ["lathi", "stick", "danda", "bamboo"]):
            return "wooden_lathi"
        if any(k in v for k in ["rod", "pipe", "knuckle", "sariya"]):
            return "iron_rod"
        if any(k in v for k in ["car", "truck", "suv", "vehicle", "motorcycle", "bike"]):
            return "motor_vehicle"
        if "acid" in v:
            return "acid"
        if any(k in v for k in ["kerosene", "petrol", "fire", "burn"]):
            return "kerosene_fire"
        return "none"

    @staticmethod
    def _normalize_injury(val: Any, death_caused: bool) -> str:
        if not val or not isinstance(val, str):
            return "fatal_trauma" if death_caused else "none"
        v = val.strip().lower()
        canonical = {
            "fatal_brain_damage", "fatal_burns", "fatal_gunshot", "fatal_trauma",
            "bone_fracture_grievous", "critical_penetrating", "minor_superficial", "none",
        }
        if v in canonical:
            return v
        if death_caused:
            if any(k in v for k in ["brain", "head", "skull", "intracranial", "craniocerebral"]):
                return "fatal_brain_damage"
            if any(k in v for k in ["burn", "fire", "kerosene"]):
                return "fatal_burns"
            if any(k in v for k in ["gun", "bullet", "shot"]):
                return "fatal_gunshot"
            return "fatal_trauma"
        if any(k in v for k in ["fracture", "grievous", "disfigure", "amputat"]):
            return "bone_fracture_grievous"
        if any(k in v for k in ["penetrat", "critical", "puncture", "graze"]):
            return "critical_penetrating"
        if any(k in v for k in ["minor", "superficial", "simple", "bruise", "scratch"]):
            return "minor_superficial"
        return "none"

    def _sanitize_llm_dict(self, raw_json: Dict[str, Any]) -> LegalIngredients:
        """Coerces messy LLM JSON types into strict LegalIngredients without raising ValidationError."""
        death = self._coerce_bool(raw_json.get("death_caused"), default=False)
        gender_raw = str(raw_json.get("victim_gender") or "unknown").strip().lower()
        gender = gender_raw if gender_raw in {"male", "female", "other", "unknown"} else "unknown"

        plea_raw = str(raw_json.get("plea_entered") or "not_guilty").strip().lower()
        plea = "guilty" if "guilty" in plea_raw and "not" not in plea_raw else "not_guilty"

        return LegalIngredients(
            weapon_type=self._normalize_weapon(raw_json.get("weapon_type")),
            injury_severity=self._normalize_injury(raw_json.get("injury_severity"), death),
            death_caused=death,
            victim_age=self._coerce_int(raw_json.get("victim_age"), default=None, min_val=0),
            victim_gender=gender,
            intent_premeditated=self._coerce_bool(raw_json.get("intent_premeditated"), default=False),
            num_accused=self._coerce_int(raw_json.get("num_accused"), default=1, min_val=1) or 1,
            prior_convictions=self._coerce_int(raw_json.get("prior_convictions"), default=0, min_val=0) or 0,
            plea_entered=plea,
            delay_days=self._coerce_int(raw_json.get("delay_days"), default=0, min_val=0) or 0,
            property_value=self._coerce_float(raw_json.get("property_value"), default=0.0),
        )

    def extract(self, fir_text: str) -> LegalIngredients:
        """
        Extracts structured crime attributes from raw FIR narrative.
        Falls back gracefully to deterministic extraction if the LLM fails or outputs empty JSON.
        """
        self.last_error = None
        if self.llm_callable:
            try:
                raw_json = self.llm_callable(fir_text)
                if isinstance(raw_json, str):
                    raw_json = LLMProvider.extract_json_from_text(raw_json)
                if isinstance(raw_json, dict) and raw_json:
                    self.last_source = "llm"
                    return self._sanitize_llm_dict(raw_json)
                self.last_error = "LLM returned empty or unparseable JSON; used deterministic fallback."
            except Exception as e:
                self.last_error = f"LLM extraction failed ({e}); used deterministic fallback."
                print(f"[Extractor Warning] {self.last_error}")

        self.last_source = "rule_based_offline"
        return self._rule_based_extract(fir_text)

    def _rule_based_extract(self, text: str) -> LegalIngredients:
        text_lower = text.lower()

        # 1. Death caused
        death_keywords = ["succumbed", "dead", "death", "killed", "died", "murdered", "fatal", "lifeless", "body found"]
        death_caused = any(kw in text_lower for kw in death_keywords)

        # 2. Weapon detection
        weapon = "none"
        if re.search(r"\b(axe|hatchet|kulhari)\b", text_lower):
            weapon = "sharp_axe"
        elif re.search(r"\b(sword|talwar|dagger|machete|chhuri)\b", text_lower):
            weapon = "sharp_sword_dagger"
        elif re.search(r"\b(knife|blade)\b", text_lower):
            weapon = "knife"
        elif re.search(r"\b(pistol|revolver|gun|firearm|bullet|rifle|shotgun|country-made)\b", text_lower):
            weapon = "firearm_pistol"
        elif re.search(r"\b(lathi|stick|danda|bamboo)\b", text_lower):
            weapon = "wooden_lathi"
        elif re.search(r"\b(iron rod|iron pipe|iron knuckle|sariya)\b", text_lower):
            weapon = "iron_rod"
        elif re.search(r"\b(car|truck|bus|suv|motorcycle|vehicle|rash driving)\b", text_lower):
            weapon = "motor_vehicle"
        elif re.search(r"\b(acid|chemical)\b", text_lower):
            weapon = "acid"
        elif re.search(r"\b(kerosene|petrol|fire|burn)\b", text_lower):
            weapon = "kerosene_fire"

        # 3. Injury severity
        injury = "none"
        if death_caused:
            if "burn" in text_lower or "kerosene" in text_lower:
                injury = "fatal_burns"
            elif "head" in text_lower or "brain" in text_lower or "skull" in text_lower or "intracranial" in text_lower:
                injury = "fatal_brain_damage"
            elif "gunshot" in text_lower or "bullet" in text_lower:
                injury = "fatal_gunshot"
            else:
                injury = "fatal_trauma"
        else:
            if re.search(r"\b(fracture|nasal bone|amputation|grievous|disfigurement|permanent)\b", text_lower):
                injury = "bone_fracture_grievous"
            elif re.search(r"\b(puncture|penetrating|graze|critical|icusurgical)\b", text_lower):
                injury = "critical_penetrating"
            elif re.search(r"\b(superficial|bruise|scratch|abrasion|simple hurt|laceration)\b", text_lower):
                injury = "minor_superficial"

        # 4. Intent / Premeditation
        premeditated = False
        if re.search(r"\b(ambush|pre-planned|conspiracy|waited|stalked|preparation|concealed weapon|lying in wait)\b", text_lower):
            premeditated = True
        elif re.search(r"\b(sudden quarrel|heat of passion|sudden fight|accidental|without premeditation)\b", text_lower):
            premeditated = False
        elif weapon in ["sharp_axe", "firearm_pistol", "sharp_sword_dagger"] and death_caused:
            premeditated = True

        # 5. Number of accused
        num_accused = 1
        num_match = re.search(r"\b([0-9]+)\s+(accused|persons|assailants|men)\b", text_lower)
        if num_match:
            num_accused = int(num_match.group(1))
        elif re.search(r"\b(five|5)\b", text_lower) and "accused" in text_lower:
            num_accused = 5
        elif re.search(r"\b(four|4)\b", text_lower) and "accused" in text_lower:
            num_accused = 4
        elif re.search(r"\b(three|3)\b", text_lower) and "accused" in text_lower:
            num_accused = 3
        elif re.search(r"\b(two|2|both)\b", text_lower) and "accused" in text_lower:
            num_accused = 2

        # 6. Victim gender & age
        gender = "unknown"
        if re.search(r"\b(woman|female|girl|wife|daughter|mother|lady)\b", text_lower):
            gender = "female"
        elif re.search(r"\b(man|male|boy|husband|son|father|gentleman)\b", text_lower):
            gender = "male"

        age = None
        age_match = re.search(r"\b([0-9]{1,2})\s*years?\s*old\b|\baged?\s*([0-9]{1,2})\b", text_lower)
        if age_match:
            val = age_match.group(1) or age_match.group(2)
            age = int(val)

        # 7. Property value
        prop_val = 0.0
        val_match = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\s*(lakh|crore|thousand|rupees|inr)\b", text_lower)
        if val_match:
            amount = float(val_match.group(1))
            unit = val_match.group(2)
            if unit == "lakh":
                prop_val = amount * 100000
            elif unit == "crore":
                prop_val = amount * 10000000
            elif unit == "thousand":
                prop_val = amount * 1000
            else:
                prop_val = amount

        # 8. Plea
        plea = "not_guilty"
        if "pleaded guilty" in text_lower or "confessed" in text_lower or "admitted" in text_lower:
            plea = "guilty"

        # 9. Delay in reporting
        delay = 0
        delay_match = re.search(r"\b([0-9]+)\s*days?\s*delay\b", text_lower)
        if delay_match:
            delay = int(delay_match.group(1))

        return LegalIngredients(
            weapon_type=weapon,
            injury_severity=injury,
            death_caused=death_caused,
            victim_age=age,
            victim_gender=gender,
            intent_premeditated=premeditated,
            num_accused=num_accused,
            prior_convictions=1 if "habitual" in text_lower or "prior record" in text_lower else 0,
            plea_entered=plea,
            delay_days=delay,
            property_value=prop_val,
        )
