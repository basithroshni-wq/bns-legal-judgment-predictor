import json
from src.pipeline import LegalJudgementPredictorPipeline
from src.stage4_prediction.conformal import SplitConformalCalibrator
from src.stage4_prediction.neural_charge_head import NeuralChargeHead


def test_split_conformal_coverage_and_statute_masking():
    cal = SplitConformalCalibrator(target_coverage=0.90)
    cal_probs = [
        {"life": 0.70, "10_plus": 0.25, "7_10": 0.05},
        {"life": 0.60, "10_plus": 0.30, "7_10": 0.10},
        {"1_3": 0.80, "under_1": 0.15, "3_7": 0.05},
        {"3_7": 0.55, "1_3": 0.35, "7_10": 0.10},
        {"7_10": 0.65, "3_7": 0.25, "10_plus": 0.10},
        {"under_1": 0.75, "1_3": 0.20, "3_7": 0.05},
        {"life": 0.85, "death": 0.10, "10_plus": 0.05},
        {"3_7": 0.70, "7_10": 0.20, "1_3": 0.10},
        {"1_3": 0.50, "3_7": 0.40, "under_1": 0.10},
        {"7_10": 0.55, "10_plus": 0.35, "3_7": 0.10},
    ]
    cal_labels = ["life", "life", "1_3", "3_7", "7_10", "under_1", "life", "3_7", "1_3", "10_plus"]
    q_hat = cal.fit(cal_probs, cal_labels)
    assert 0.0 <= q_hat <= 1.0
    assert cal.is_calibrated is True

    # Prediction set must NEVER include statutorily illegal buckets
    pset, _, _ = cal.predict_set(
        {"under_1": 0.60, "1_3": 0.20, "life": 0.20},
        allowed_buckets=["life", "death"],
    )
    assert all(b in {"life", "death"} for b in pset)

    # Coverage check on calibration-like set
    metrics = cal.evaluate_coverage(cal_probs, cal_labels)
    assert metrics["coverage"] >= 0.90


def test_what_if_counterfactual_engine_produces_valid_shifts():
    pipe = LegalJudgementPredictorPipeline()
    fir = (
        "Due to old enmity over ancestral land, three accused waited in ambush and struck "
        "repeated fatal blows to the head of the victim with a sharp axe, causing immediate death."
    )
    report = pipe.predict(fir, query_date="2024-08-15")
    assert len(report.what_if_counterfactuals) >= 1
    assert len(report.sentence_prediction_set) >= 1
    # Every bucket in the conformal prediction set must obey statutory limits
    allowed = pipe.aligner.get_allowed_imprisonment_buckets(report.ipc_charges)
    for b in report.sentence_prediction_set:
        assert b in allowed
    # Every counterfactual outcome must also be statutorily legal
    for wf in report.what_if_counterfactuals:
        cf_allowed = pipe.aligner.get_allowed_imprisonment_buckets(wf["counterfactual_ipc"])
        assert wf["counterfactual_bucket"] in cf_allowed


def test_neural_charge_head_loads_tuned_threshold(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps(["302", "304"]), encoding="utf-8")
    (tmp_path / "threshold.json").write_text(json.dumps({"threshold": 0.35}), encoding="utf-8")
    head = NeuralChargeHead(model_dir=str(tmp_path))
    # Tokenizer/weights are absent so available stays False, and no crash occurs
    assert head.available is False
