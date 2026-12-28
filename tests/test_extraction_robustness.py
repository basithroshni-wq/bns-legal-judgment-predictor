import json
import os
import pytest
from src.pipeline import LegalJudgementPredictorPipeline
from src.stage1_understanding.extractor import IngredientExtractor
from src.stage1_understanding.validator import FactValidator
from src.stage3_retrieval.bm25_similarity import BM25Similarity
from src.stage2_graph.case_base_kg import CaseBaseLegalKG


@pytest.fixture(scope="module")
def pipeline():
    return LegalJudgementPredictorPipeline()


def test_transliterated_and_unseen_vocabulary():
    ext = IngredientExtractor()

    ing_katta = ext.extract("Accused pulled out a desi katta and opened fire; victim survived after surgery.")
    assert ing_katta.weapon_type == "firearm_pistol"
    assert ing_katta.weapon_category == "firearm"
    assert ing_katta.death_caused is False

    ing_poison = ext.extract("Accused laced the tea with celphos pesticide; victim breathed his last at home.")
    assert ing_poison.weapon_type == "poison_toxic"
    assert ing_poison.injury_severity == "fatal_poisoning"
    assert ing_poison.death_caused is True

    ing_lig = ext.extract("Victim was found lifeless, strangled to death with a dupatta.")
    assert ing_lig.weapon_type == "ligature"
    assert ing_lig.injury_severity == "fatal_asphyxia"
    assert ing_lig.death_caused is True


def test_fuzzy_matching_handles_typos():
    ext = IngredientExtractor()
    ing = ext.extract("Accused hid in ambus carrying a pistal and caused severe fractur to shoulder.")
    assert ing.weapon_type == "firearm_pistol"
    assert ing.injury_severity == "bone_fracture_grievous"
    assert ing.intent_premeditated is True


def test_negation_prevents_false_positives():
    ext = IngredientExtractor()
    ing = ext.extract("No weapon was used, victim escaped unhurt, did not die, and acted without premeditation.")
    assert ing.death_caused is False
    assert ing.weapon_type == "none"
    assert ing.injury_severity == "none"
    assert ing.intent_premeditated is False


def test_indian_currency_parsing():
    ext = IngredientExtractor()
    assert ext.extract("Looted gold worth Rs. 1,50,000/- from shop.").property_value == 150000.0
    assert ext.extract("Swindled ₹4.2 lakh through UPI.").property_value == 420000.0
    assert ext.extract("Stole electronics worth 25k from flat.").property_value == 25000.0


def test_span_grounded_validator():
    validator = FactValidator()
    ext = IngredientExtractor()

    # Valid LLM synonym with verbatim span should NOT trigger HAL_WARNING
    fir_valid = "The attacker bludgeoned him using a heavy granite slab until he passed away."
    llm_valid = ext._sanitize_llm_dict({
        "weapon_type": "blunt_heavy",
        "weapon_raw": "heavy granite slab",
        "death_caused": True,
        "evidence_spans": {
            "weapon_type": "heavy granite slab",
            "death_caused": "passed away",
        },
    })
    sanitized, logs = validator.validate(fir_valid, llm_valid)
    assert sanitized.death_caused is True
    assert not any("HAL_" in log for log in logs)

    # Hallucinated LLM death claim with fake span MUST be corrected
    fir_alive = "The victim suffered a minor scratch on the arm and went home safely."
    llm_hallucinated = ext._sanitize_llm_dict({
        "death_caused": True,
        "evidence_spans": {"death_caused": "succumbed to fatal wounds"},
    })
    sanitized_bad, logs_bad = validator.validate(fir_alive, llm_hallucinated)
    assert sanitized_bad.death_caused is False
    assert any("HAL_CORRECTION" in log for log in logs_bad)


def test_bm25_retrieves_nonviolent_precedents():
    kg = CaseBaseLegalKG()
    precedents = kg.get_admissible_precedents("2024-08-01")
    bm25 = BM25Similarity()
    ranked = bm25.compute_similarity(
        "Fake recruitment officer swindled applicants with forged joining letters and fake seals.",
        precedents,
    )
    assert ranked[0][0] == "CASE_2022_HC_221"
    assert ranked[0][1] == 1.0


def test_fuzzy_guard_and_homonyms_and_lemmas():
    ext = IngredientExtractor()

    # Valid English words near lexicon terms must NOT trigger false-positive typo matches
    ing_postal = ext.extract("A postal parcel arrived at the office near the mortar wall.")
    assert ing_postal.weapon_type == "none"
    assert ing_postal.death_caused is False

    # Legal/corporate homonyms must NOT trigger death/arson
    ing_deed = ext.extract("The accused executed a sale deed and was later fired from his job.")
    assert ing_deed.death_caused is False
    assert ing_deed.weapon_type == "none"

    # Irregular verb lemmas
    ing_slew = ext.extract("The attacker slew the watchman and had stolen gold ornaments.")
    assert ing_slew.death_caused is True
    assert "theft_snatching" in ing_slew.offence_tags


def test_all_20_detailed_firs_no_violations_and_temporal_safety(pipeline):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eval_path = os.path.join(base_dir, "data", "eval_firs_20.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    assert len(cases) == 20
    for case in cases:
        report = pipeline.predict(case["fir_text"], query_date=case["query_date"])
        assert len(report.ipc_charges) > 0
        assert len(report.bns_charges) > 0

        # Strict statutory bound check (0% violations)
        allowed = pipeline.aligner.get_allowed_imprisonment_buckets(report.ipc_charges)
        assert report.imprisonment_bucket in allowed, (
            f"{case['fir_id']}: bucket {report.imprisonment_bucket} not in {allowed} for {report.ipc_charges}"
        )

        # Strict temporal guard check (no precedent >= query_date)
        for p in report.retrieved_precedents:
            assert p["decision_date"] < case["query_date"], (
                f"{case['fir_id']}: leaked future precedent {p['case_id']} ({p['decision_date']})"
            )

        # Key factual assertions
        ing = report.extracted_ingredients
        exp = case["expected_facts"]
        if "death_caused" in exp:
            assert ing["death_caused"] == exp["death_caused"], f"{case['fir_id']} death_caused mismatch"
        if "weapon_category" in exp:
            assert ing["weapon_category"] == exp["weapon_category"], f"{case['fir_id']} weapon_category mismatch"
        if "intent_premeditated" in exp:
            assert ing["intent_premeditated"] == exp["intent_premeditated"], f"{case['fir_id']} intent mismatch"
        if "offence_tags_contains" in exp:
            for tag in exp["offence_tags_contains"]:
                assert tag in ing["offence_tags"], f"{case['fir_id']} missing tag {tag} in {ing['offence_tags']}"
