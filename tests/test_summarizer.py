import io
import json
from src.core.document_reader import DocumentReader
from src.pipeline import LegalJudgementPredictorPipeline
from src.stage3_retrieval.rank_fusion import LearnedRankFusion
from src.stage4_prediction.neural_charge_head import NeuralChargeHead
from src.stage4_prediction.summarizer import LegalSummarizer, split_legal_sentences


def test_legal_sentence_splitter_respects_abbreviations():
    text = (
        "FIR registered at P.S. Kotwali u/s Sec. 302 IPC on Dt. 12.08.2024 against Mr. Ramesh. "
        "Cash worth Rs. 4.2 lakh was looted during the robbery. "
        "The injured victim Dr. Mehta survived after emergency surgery."
    )
    sents = split_legal_sentences(text)
    assert len(sents) == 3
    assert "Sec. 302" in sents[0]
    assert "Rs. 4.2 lakh" in sents[1]


def test_extractive_summary_is_100_percent_verbatim():
    pipe = LegalJudgementPredictorPipeline()
    fir = (
        "On a rainy evening near the market square, several vendors were closing their shops as usual. "
        "Suddenly two armed men arrived on a street corner carrying a sharp axe concealed under a shawl. "
        "Due to old enmity over ancestral land, they attacked Ramesh on the skull causing fatal craniocerebral injury. "
        "The victim died on the spot before an ambulance could arrive. "
        "Shopkeepers later cooperated with police to record witness statements."
    )
    report = pipe.predict(fir, query_date="2024-09-01")
    assert report.summary_mode == "extractive_offline"
    assert len(report.key_sentences) <= 4
    for s in report.key_sentences:
        assert s in fir
    assert report.executive_brief is not None
    assert "Statutory Assessment" in (report.markdown_report or "")


def test_llm_summary_consistency_guard_catches_hallucinations():
    summarizer = LegalSummarizer()
    # Hallucinated IPC section must be rejected
    ok_sec, issues_sec = summarizer._verify_summary_consistency(
        "The accused is charged under IPC 376 and BNS 109.",
        allowed_ipc=["307"],
        allowed_bns=["109"],
        death_caused=False,
    )
    assert ok_sec is False
    assert any("376" in i for i in issues_sec)

    # Death contradiction when victim survived must be rejected
    ok_death, issues_death = summarizer._verify_summary_consistency(
        "The victim died immediately from gunshot wounds.",
        allowed_ipc=["307"],
        allowed_bns=["109"],
        death_caused=False,
    )
    assert ok_death is False
    assert any("death_caused=False" in i for i in issues_death)

    # Clean grounded summary passes
    ok_good, issues_good = summarizer._verify_summary_consistency(
        "Accused fired a pistol causing injury; victim survived. Applicable charges are IPC 307 (BNS 109).",
        allowed_ipc=["307"],
        allowed_bns=["109"],
        death_caused=False,
    )
    assert ok_good is True
    assert issues_good == []


def test_split_facts_and_verdict_prevents_leakage():
    full_judgment = (
        "The complainant reported that two accused entered the warehouse at night and stole copper wires worth Rs. 25,000. "
        "No weapon was carried and no injury was inflicted upon the guard.\n\n"
        "FINAL ORDER:\n"
        "The accused are convicted under Section 379 IPC and sentenced to undergo 1 year imprisonment."
    )
    facts, verdict, stripped = DocumentReader.split_facts_and_verdict(full_judgment)
    assert stripped is True
    assert "copper wires" in facts
    assert "FINAL ORDER" not in facts
    assert "convicted under Section 379" in verdict

    pipe = LegalJudgementPredictorPipeline()
    report = pipe.predict(full_judgment, query_date="2024-08-01")
    assert report.verdict_text_stripped is True


def test_docx_extraction_round_trip():
    import docx

    doc = docx.Document()
    doc.add_paragraph("FIR No. 45/2024")
    doc.add_paragraph("Accused attacked the victim with a sharp axe causing fatal head injury.")
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    extracted = DocumentReader.extract_text(buf.read(), filename="sample_fir.docx")
    assert "sharp axe" in extracted
    assert "fatal head injury" in extracted


def test_optional_learned_fusion_and_neural_head_graceful(tmp_path):
    w_path = tmp_path / "fusion_weights.json"
    w_path.write_text(json.dumps({"ppr": 0.4, "wl": 0.2, "ot": 0.1, "bm25": 0.3}), encoding="utf-8")
    fusion = LearnedRankFusion(weights_path=str(w_path))
    assert fusion.weights_source == "learned_file"
    assert fusion.weights["ppr"] == 0.4

    head = NeuralChargeHead(model_dir=str(tmp_path / "missing_model"))
    assert head.available is False
    assert head.predict_proba("sample text") == {}
