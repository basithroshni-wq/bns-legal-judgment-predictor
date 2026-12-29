"""
Post-hoc Temperature Scaling for the fine-tuned `InLegalBERT` `IL-TUR/lsi` model.
Fixes probability overconfidence (`ECE = 0.3172` from `weighted_bce` positive
upweighting) with ZERO retraining!

Fits a single scalar temperature `T > 0` minimizing multi-label BCE/NLL on
`ilsi_dev` (`10,181` rows), evaluates calibrated **10-bin ECE**, **micro/macro-F1**,
and **Split Conformal Coverage Curve** on untouched `ilsi_test` (`13,019` rows),
and saves `temperature.json` into `--model-dir` plus `results/conformal_iltur_calibrated.json`.

Usage (Colab/Kaggle T4 GPU — ~3 min total):
    python scripts/calibrate_temperature_iltur.py \
      --model-dir models/inlegalbert_charges \
      --val-file data/processed/ilsi_dev.jsonl \
      --test-file data/processed/ilsi_test.jsonl
"""
import argparse
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_inlegalbert_charges import (
    THRESHOLD_GRID,
    compute_conformal_report,
    evaluate_probs,
    load_jsonl,
)


def collect_logits(model, tokenizer, rows: List[Dict], label2id: Dict[str, int], max_len: int, batch_size: int, device: str):
    import numpy as np
    import torch

    texts = [" ".join(str(x) for x in r["text"])[:3500] if isinstance(r.get("text"), list) else str(r.get("text", ""))[:3500] for r in rows]
    num_labels = len(label2id)
    gold = np.zeros((len(rows), num_labels), dtype=np.float32)
    for i, r in enumerate(rows):
        lbls = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]
        for lbl in lbls:
            idx = label2id.get(str(lbl))
            if idx is not None:
                gold[i, idx] = 1.0

    logits_chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_txt = texts[start : start + batch_size]
            enc = tokenizer(
                batch_txt, truncation=True, padding=True, max_length=max_len, return_tensors="pt"
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(**enc).logits
            logits_chunks.append(out.float().cpu().numpy())
    return np.vstack(logits_chunks), gold


def fit_temperature(val_logits, val_gold) -> float:
    import numpy as np
    from scipy.optimize import minimize_scalar

    def bce_nll(temp: float) -> float:
        scaled = np.clip(val_logits / temp, -30.0, 30.0)
        # Numerically stable BCE with logits
        loss = np.maximum(scaled, 0.0) - scaled * val_gold + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean())

    res = minimize_scalar(bce_nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x)


def sigmoid_np(x):
    import numpy as np
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/inlegalbert_charges")
    parser.add_argument("--val-file", default="data/processed/ilsi_dev.jsonl")
    parser.add_argument("--test-file", default="data/processed/ilsi_test.jsonl")
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-json", default="results/conformal_iltur_calibrated.json")
    args = parser.parse_args()

    import numpy as np
    import torch
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    with open(os.path.join(args.model_dir, "labels.json"), "r", encoding="utf-8") as f:
        labels = [str(x) for x in json.load(f)]
    label2id = {lbl: i for i, lbl in enumerate(labels)}

    val_rows = load_jsonl(args.val_file)
    test_rows = load_jsonl(args.test_file)
    print(f"Loaded val={len(val_rows)}, test={len(test_rows)}, labels={len(labels)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()

    print("Collecting dev logits...", flush=True)
    v_logits, v_gold = collect_logits(model, tokenizer, val_rows, label2id, args.max_len, args.batch_size, device)
    print("Collecting test logits...", flush=True)
    t_logits, t_gold = collect_logits(model, tokenizer, test_rows, label2id, args.max_len, args.batch_size, device)

    # Uncalibrated baseline
    uncal_v_p, uncal_t_p = sigmoid_np(v_logits), sigmoid_np(t_logits)
    uncal_conf = compute_conformal_report(uncal_v_p, v_gold, uncal_t_p, t_gold)

    # Fit scalar temperature T minimizing NLL on dev only
    temp = fit_temperature(v_logits, v_gold)
    cal_v_p, cal_t_p = sigmoid_np(v_logits / temp), sigmoid_np(t_logits / temp)

    # Re-tune F1 threshold on calibrated dev probabilities
    best_thr, best_micro = 0.50, -1.0
    for thr in [round(0.10 + 0.05 * i, 2) for i in range(16)]:  # 0.10 .. 0.85
        sc = float(f1_score(v_gold.astype(int), (cal_v_p >= thr).astype(int), average="micro", zero_division=0))
        if sc > best_micro:
            best_micro, best_thr = sc, thr

    cal_test_metrics = evaluate_probs(cal_t_p, t_gold.astype(int), best_thr)
    cal_conf = compute_conformal_report(cal_v_p, v_gold.astype(int), cal_t_p, t_gold.astype(int))
    cal_conf["temperature"] = round(temp, 4)
    cal_conf["uncalibrated_ece_10bin"] = uncal_conf["ece_10bin"]
    cal_conf["calibrated_threshold"] = best_thr
    cal_conf["calibrated_test_metrics"] = cal_test_metrics

    uncal_90 = next((c for c in uncal_conf["coverage_curve"] if c["target_coverage"] == 0.90), {})
    cal_90 = next((c for c in cal_conf["coverage_curve"] if c["target_coverage"] == 0.90), {})
    print(f"\nOptimal Temperature T = {temp:.4f}")
    print(f"ECE (10-bin): {uncal_conf['ece_10bin']:.4f} -> {cal_conf['ece_10bin']:.4f}")
    print(f"Conformal @0.90: uncal={uncal_90} | cal={cal_90}")
    print(f"Test metrics (thr={best_thr:.2f}): {cal_test_metrics}")

    with open(os.path.join(args.model_dir, "temperature.json"), "w", encoding="utf-8") as f:
        json.dump({"temperature": round(temp, 4), "calibrated_threshold": best_thr}, f, indent=2)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(cal_conf, f, indent=2)
    print(f"Saved -> {args.model_dir}/temperature.json and {args.out_json}")


if __name__ == "__main__":
    main()
