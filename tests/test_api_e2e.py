import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from src.app.api import app


client = TestClient(app)

MURDER_FIR = (
    "Accused armed with a sharp iron axe waited in ambush for the victim near the farm. "
    "Due to old enmity over land, the accused dealt repeated fatal blows to the head and neck, "
    "causing immediate death due to craniocerebral damage."
)


def test_health_and_sections_and_bns_zero_shot():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert data["sections_loaded"] >= 50
    assert data["bns_zero_shot_count"] >= 50
    assert "inlegalbert_active" in data

    rs = client.get("/api/sections")
    assert rs.status_code == 200
    assert rs.json()["count"] >= 50

    rz = client.get("/api/bns-zero-shot", params={"q": "syndicate organised extortion cyber crime", "top_k": 3})
    assert rz.status_code == 200
    zdata = rz.json()
    assert len(zdata["matches"]) >= 1
    assert zdata["matches"][0]["bns_section"]


def test_extract_predict_summarize_counterfactuals():
    re = client.post("/api/extract", json={"fir_text": MURDER_FIR})
    assert re.status_code == 200
    ing = re.json()
    assert ing["death_caused"] is True
    assert ing["intent_premeditated"] is True

    rp = client.post("/api/predict", json={"fir_text": MURDER_FIR, "query_date": "2024-08-15"})
    assert rp.status_code == 200
    rep = rp.json()
    assert "302" in rep["ipc_charges"]
    assert len(rep["zero_shot_bns_matches"]) >= 1
    assert len(rep["sentence_prediction_set"]) >= 1
    assert rep["case_summary"]

    rsum = client.post("/api/summarize", json={"fir_text": MURDER_FIR})
    assert rsum.status_code == 200
    assert rsum.json()["summary_mode"] == "extractive_offline"
    assert len(rsum.json()["key_sentences"]) >= 1

    rcf = client.post("/api/counterfactuals", json={"fir_text": MURDER_FIR})
    assert rcf.status_code == 200
    assert len(rcf.json()["what_if_counterfactuals"]) >= 1


def test_file_upload_endpoints_and_error_handling():
    # TXT upload
    txt_bytes = MURDER_FIR.encode("utf-8")
    r_txt = client.post(
        "/api/predict-file",
        files={"file": ("fir.txt", io.BytesIO(txt_bytes), "text/plain")},
        data={"query_date": "2024-08-15", "top_k": "4"},
    )
    assert r_txt.status_code == 200
    assert "302" in r_txt.json()["ipc_charges"]

    # Non-PDF sent to /api/predict-pdf must return 400
    r_bad_pdf = client.post(
        "/api/predict-pdf",
        files={"file": ("fir.txt", io.BytesIO(txt_bytes), "text/plain")},
    )
    assert r_bad_pdf.status_code == 400

    # Empty FIR must return 400
    assert client.post("/api/predict", json={"fir_text": "   "}).status_code == 400
    assert client.get("/api/bns-zero-shot", params={"q": "  "}).status_code == 400
