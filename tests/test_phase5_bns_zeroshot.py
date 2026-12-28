import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_ilsi_label_map import build_label_map, extract_ipc_from_statute_record
from src.pipeline import LegalJudgementPredictorPipeline
from src.stage4_prediction.bns_zero_shot import BNSZeroShotMatcher
from src.stage4_prediction.conformal import SplitConformalCalibrator
from src.stage4_prediction.neural_charge_head import NeuralChargeHead


def test_build_ilsi_label_map_parses_ipc_and_skips_non_ipc(tmp_path):
    statutes = [
        {"id": 0, "text": "Section 302 of the Indian Penal Code - Punishment for murder"},
        {"id": 1, "statute": "IPC Section 304A causing death by negligence"},
        {"id": 2, "text": "Section 482 of Cr.P.C. - Saving of inherent powers of High Court"},
    ]
    stat_path = tmp_path / "ilsi_statutes.jsonl"
    stat_path.write_text("\n".join(json.dumps(r) for r in statutes), encoding="utf-8")

    code, _, is_ipc = extract_ipc_from_statute_record(statutes[0])
    assert code == "302" and is_ipc is True

    code2, _, is_ipc2 = extract_ipc_from_statute_record(statutes[2])
    assert is_ipc2 is False

    out_dir = tmp_path / "model"
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    summary = build_label_map(
        statutes_path=str(stat_path),
        mapping_path=os.path.join(base_dir, "data", "ipc_bns_mapping.json"),
        out_dir=str(out_dir),
    )
    assert summary["decoded_ipc"] == 2
    assert summary["verified_in_core_mapping"] == 2
    lmap = json.loads((out_dir / "label_map_ipc.json").read_text(encoding="utf-8"))
    assert lmap["0"] == "302"
    assert lmap["1"] == "304A"


def test_build_ilsi_label_map_handles_real_iltur_section_id_format(tmp_path):
    statutes = [
        {"id": "Section 2", "text": "Punishment of offences committed within India."},
        {"id": "Section 302", "text": "Punishment for murder; see also Cr.P.C. and Section 304."},
        {"id": "Section 323", "text": "Except in the case provided for by Section 334, punishment for hurt."},
    ]
    stat_path = tmp_path / "ilsi_statutes.jsonl"
    stat_path.write_text("\n".join(json.dumps(r) for r in statutes), encoding="utf-8")
    out_dir = tmp_path / "model"
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    summary = build_label_map(
        statutes_path=str(stat_path),
        mapping_path=os.path.join(base_dir, "data", "ipc_bns_mapping.json"),
        out_dir=str(out_dir),
    )
    assert summary["decoded_ipc"] == 3
    lmap = json.loads((out_dir / "label_map_ipc.json").read_text(encoding="utf-8"))
    assert lmap == {"0": "2", "1": "302", "2": "323"}


def test_neural_charge_head_decodes_label_map_ipc(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps(["0", "1"]), encoding="utf-8")
    (tmp_path / "threshold.json").write_text(json.dumps({"threshold": 0.55}), encoding="utf-8")
    (tmp_path / "label_map_ipc.json").write_text(json.dumps({"0": "302", "1": "304A"}), encoding="utf-8")
    head = NeuralChargeHead(model_dir=str(tmp_path))
    assert head.decode_label("0") == "302"
    assert head.decode_label("1") == "304A"
    assert head.decode_label("999") == "999"
    assert head.available is False


def test_bns_zero_shot_matcher_fallback_and_custom_defs(tmp_path):
    # 1. Fallback to ipc_bns_mapping.json when bns_definitions.json is absent
    matcher_fb = BNSZeroShotMatcher(definitions_path=str(tmp_path / "missing.json"))
    assert matcher_fb.source == "ipc_bns_mapping_fallback"
    hits = matcher_fb.match("rash driving causing death by negligence motorcycle", top_k=3)
    assert len(hits) >= 1
    assert any("106" in h["bns_section"] for h in hits)

    # 2. Custom HF-style definitions JSON
    defs = [
        {
            "section": "BNS 103",
            "title": "Punishment for murder",
            "definition": "Whoever commits murder shall be punished with death or imprisonment for life.",
        },
        {
            "section": "BNS 111",
            "title": "Organised crime",
            "definition": "Any continuing unlawful activity including kidnapping, robbery, extortion, or cyber-crimes by a syndicate.",
        },
    ]
    def_path = tmp_path / "bns_definitions.json"
    def_path.write_text(json.dumps(defs), encoding="utf-8")
    matcher_hf = BNSZeroShotMatcher(definitions_path=str(def_path))
    assert matcher_hf.source == "bns_definitions_hf"
    org_hits = matcher_hf.match("syndicate committed organised extortion and kidnapping", top_k=2)
    assert org_hits[0]["bns_section"] == "111"
    assert org_hits[0]["mode"] == "bm25"


def test_conformal_params_round_trip(tmp_path):
    params_path = tmp_path / "conformal_params.json"
    cal = SplitConformalCalibrator(target_coverage=0.90, params_path=str(params_path))
    cal.fit(
        [{"life": 0.8, "10_plus": 0.2}, {"3_7": 0.6, "7_10": 0.4}, {"1_3": 0.7, "under_1": 0.3}],
        ["life", "3_7", "1_3"],
    )
    cal.save(str(params_path))

    reloaded = SplitConformalCalibrator(params_path=str(params_path))
    assert reloaded.is_calibrated is True
    assert abs(reloaded.q_hat - cal.q_hat) < 1e-6
    assert abs(reloaded.target_coverage - 0.90) < 1e-6


def test_pipeline_includes_zero_shot_bns_matches():
    pipe = LegalJudgementPredictorPipeline()
    report = pipe.predict(
        "Accused driving a heavy truck recklessly at high speed hit a pedestrian causing fatal death.",
        query_date="2024-08-15",
    )
    assert len(report.zero_shot_bns_matches) >= 1
    assert "bns_section" in report.zero_shot_bns_matches[0]
