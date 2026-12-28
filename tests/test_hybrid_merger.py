from src.stage1_understanding.extractor import IngredientExtractor
from src.stage1_understanding.validator import FactValidator


def test_hybrid_merger_preserves_lexicon_and_gains_llm_gender():
    """Reproduces exact complementary cases observed on Colab Tesla T4 GPU."""
    # 1. FIR_01: LLM missed transliterated 'farsa' -> 'other'; hybrid keeps 'sharp_axe'
    def fake_llm_farsa(_text: str):
        return {
            "weapon_type": "other",
            "weapon_category": "sharp",
            "death_caused": True,
            "victim_gender": "male",
            "intent_premeditated": True,
            "evidence_spans": {"death_caused": "True", "injury_severity": "fatal_brain_damage"},
        }

    ext = IngredientExtractor(llm_callable=fake_llm_farsa, merge_strategy="hybrid")
    ing = ext.extract("Three accused waited in ambush and struck Devendra on the skull with a sharp farsa; he lost his life.")
    assert ext.last_source == "hybrid_llm_lexicon"
    assert ing.weapon_type == "sharp_axe"
    assert ing.death_caused is True
    assert ing.evidence_spans.get("death_caused") != "True"

    # 2. FIR_08: Offline missed name-only gender 'Ananya'; LLM recovers 'female' and hybrid unions tags
    def fake_llm_scam(_text: str):
        return {
            "weapon_type": "none",
            "death_caused": False,
            "victim_gender": "female",
            "property_value": 420000.0,
            "offence_tags": ["fraud_deception"],
            "evidence_spans": {"victim_gender": "Complainant Ananya"},
        }

    ext2 = IngredientExtractor(llm_callable=fake_llm_scam, merge_strategy="hybrid")
    ing2 = ext2.extract(
        "Complainant Ananya reported that two accused swindled Rs. 4.2 lakh via UPI using forged appointment letters and a fake seal."
    )
    assert ing2.victim_gender == "female"
    assert "fraud_deception" in ing2.offence_tags
    assert "forgery" in ing2.offence_tags
    assert "cyber_offence" in ing2.offence_tags
    assert ing2.property_value == 420000.0

    # 3. FIR_17: LLM dropped a zero on '50 lakh' -> 500000; hybrid keeps exact lexicon parse 5000000
    def fake_llm_ransom(_text: str):
        return {
            "weapon_type": "none",
            "death_caused": True,  # hallucinated from 'death threat'
            "property_value": 500000.0,
            "num_accused": 4,
            "offence_tags": [],
        }

    ext3 = IngredientExtractor(llm_callable=fake_llm_ransom, merge_strategy="hybrid")
    ing3 = ext3.extract("Four accused kidnapped a boy demanding Rs. 50 lakh ransom with a death threat. The boy was unhurt.")
    sanitized, _ = FactValidator().validate(
        "Four accused kidnapped a boy demanding Rs. 50 lakh ransom with a death threat. The boy was unhurt.",
        ing3,
    )
    assert sanitized.death_caused is False
    assert sanitized.property_value == 5000000.0
    assert "abduction_kidnapping" in sanitized.offence_tags
    assert "criminal_intimidation" in sanitized.offence_tags


def test_validator_tracks_grounding_stats_without_nonverbatim_spam():
    validator = FactValidator()
    ext = IngredientExtractor()
    fir = "Accused attacked with an axe causing fatal head injury."
    ing = ext._sanitize_llm_dict({
        "weapon_type": "sharp_axe",
        "death_caused": True,
        "evidence_spans": {
            "weapon_type": "attacked with an axe",
            "injury_severity": "fatal_brain_damage",  # non-verbatim enum echo
            "intent_premeditated": "True",  # non-verbatim boolean echo
        },
    })
    _, logs = validator.validate(fir, ing)
    assert not any("SPAN_WARNING" in l for l in logs)
    assert validator.last_grounding_stats["verified"] == 1
    assert validator.last_grounding_stats["skipped_non_verbatim"] == 2
