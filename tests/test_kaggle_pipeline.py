import pytest
try:
    import pymupdf as fitz
except ImportError:
    import fitz
from src.pipeline import LegalJudgementPredictorPipeline
from src.core.document_reader import DocumentReader
from src.stage1_understanding.extractor import IngredientExtractor
from src.stage1_understanding.llm_client import LLMProvider


def test_llm_provider_system_prompt():
    assert "Indian criminal law analyst" in LLMProvider.SYSTEM_PROMPT
    assert "weapon_type" in LLMProvider.SYSTEM_PROMPT
    assert "injury_severity" in LLMProvider.SYSTEM_PROMPT


def test_ollama_client_structure():
    client = LLMProvider.get_ollama_client(model="llama3:8b", host="http://localhost:11434")
    assert callable(client)


def test_extract_json_from_text_handles_markdown_and_noise():
    noisy = """Here is the extraction:
```json
{
  "weapon_type": "iron axe",
  "death_caused": true,
  "num_accused": 2
}
```
Note: extracted cleanly."""
    parsed = LLMProvider.extract_json_from_text(noisy)
    assert parsed["weapon_type"] == "iron axe"
    assert parsed["death_caused"] is True
    assert parsed["num_accused"] == 2

    # Completely invalid text returns empty dict instead of crashing
    assert LLMProvider.extract_json_from_text("no json here") == {}


def test_extractor_sanitizes_messy_llm_types():
    def messy_llm(_text: str):
        return {
            "weapon_type": "country-made pistol",
            "injury_severity": "bullet wound fatal",
            "death_caused": "yes",
            "victim_age": "unknown",
            "victim_gender": "Male",
            "intent_premeditated": "true",
            "num_accused": None,
            "property_value": None,
        }

    ext = IngredientExtractor(llm_callable=messy_llm, merge_strategy="llm_only")
    ing = ext.extract("Accused shot victim with pistol.")
    assert ext.last_source == "llm"
    assert ing.weapon_type == "firearm_pistol"
    assert ing.injury_severity == "fatal_gunshot"
    assert ing.death_caused is True
    assert ing.victim_age is None
    assert ing.victim_gender == "male"
    assert ing.intent_premeditated is True
    assert ing.num_accused == 1
    assert ing.property_value == 0.0


def test_extractor_graceful_fallback_on_llm_crash():
    def broken_llm(_text: str):
        raise RuntimeError("Simulated CUDA OOM")

    ext = IngredientExtractor(llm_callable=broken_llm)
    ing = ext.extract("Accused attacked victim with a sharp axe causing fatal head injury.")
    assert ext.last_source == "rule_based_offline"
    assert ext.last_error is not None
    assert ing.weapon_type == "sharp_axe"
    assert ing.death_caused is True


def test_load_huggingface_safe_never_crashes_on_invalid_model():
    fn, status = LLMProvider.load_huggingface_safe(
        model_id="invalid-org-does-not-exist/nonexistent-model-404",
        device="cpu",
    )
    assert fn is None
    assert status["loaded"] is False
    assert status["error"] is not None


def test_predict_from_pdf_end_to_end(tmp_path):
    pdf_path = tmp_path / "sample_fir.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "FIR No. 102/2024\nPage 1 of 1\n"
        "Accused armed with a sharp iron axe waited in ambush and struck fatal blows to the head of the victim.",
    )
    doc.save(str(pdf_path))
    doc.close()

    pipeline = LegalJudgementPredictorPipeline()
    report = pipeline.predict_from_pdf(str(pdf_path))
    assert "302" in report.ipc_charges or "34" in report.ipc_charges
    assert report.extracted_ingredients is not None
    assert report.extracted_ingredients["weapon_type"] == "sharp_axe"


def test_document_reader_handles_corrupt_pdf():
    with pytest.raises(RuntimeError):
        DocumentReader.extract_text_from_pdf(b"not-a-valid-pdf-stream")
