from typing import Tuple, List, Dict
from src.core.schema import LegalIngredients

class FactValidator:
    """
    Stage 1 Supporting Component: Validates extracted ingredients against the source
    FIR text to eliminate LLM hallucinations and enforce strict evidence grounding.
    """
    def __init__(self):
        pass

    def validate(self, fir_text: str, ingredients: LegalIngredients) -> Tuple[LegalIngredients, List[str]]:
        """
        Verifies that extracted factors are substantiated by the source text.
        Returns the sanitized LegalIngredients object and a list of validation audit logs.
        """
        audit_logs = []
        sanitized = ingredients.model_copy()
        text_lower = fir_text.lower()

        # 1. Verify death_caused
        if sanitized.death_caused:
            death_evidence = ["succumbed", "dead", "death", "killed", "died", "murdered", "fatal", "lifeless", "post-mortem", "body"]
            if not any(token in text_lower for token in death_evidence):
                sanitized.death_caused = False
                audit_logs.append("HAL_CORRECTION: 'death_caused' was True but no death tokens found in source FIR. Set to False.")

        # 2. Verify weapon
        if sanitized.weapon_type != "none":
            weapon_synonyms = {
                "sharp_axe": ["axe", "hatchet", "kulhari"],
                "sharp_sword_dagger": ["sword", "talwar", "dagger", "machete", "chhuri"],
                "knife": ["knife", "blade"],
                "firearm_pistol": ["pistol", "revolver", "gun", "firearm", "bullet", "rifle", "shotgun"],
                "wooden_lathi": ["lathi", "stick", "danda", "bamboo"],
                "iron_rod": ["rod", "pipe", "knuckle", "sariya", "iron"],
                "motor_vehicle": ["car", "truck", "bus", "suv", "motorcycle", "vehicle", "driving"],
                "acid": ["acid", "chemical"],
                "kerosene_fire": ["kerosene", "petrol", "fire", "burn"]
            }
            tokens = weapon_synonyms.get(sanitized.weapon_type, [sanitized.weapon_type])
            if not any(t in text_lower for t in tokens):
                audit_logs.append(f"HAL_WARNING: Extracted weapon '{sanitized.weapon_type}' has weak lexical presence in source text.")

        # 3. Verify premeditation consistency
        if "sudden quarrel" in text_lower or "heat of passion" in text_lower:
            if sanitized.intent_premeditated:
                sanitized.intent_premeditated = False
                audit_logs.append("LEGAL_CORRECTION: Source explicitly mentions 'sudden quarrel / heat of passion'. Overrode premeditation to False.")

        return sanitized, audit_logs
