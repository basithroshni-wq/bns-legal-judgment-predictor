"""
Honest real-to-real comparison benchmark on untouched held-out Indian Supreme Court
criminal judgments (`data/processed/real_case_base_eval.json`), comparing:
  1. `50_curated_seeds`
  2. `real_sc_corpus_only`
  3. `real_sc_plus_50_seeds`

Saves:
  - `results/real_vs_seed_comparison.csv`
  - `results/real_vs_seed_comparison.md`

Usage:
    python scripts/eval_real_vs_seed.py
    python scripts/eval_real_vs_seed.py --no-neural
"""
import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline


def eval_pool(name: str, eval_cases: List[Dict], pipe: LegalJudgementPredictorPipeline) -> Dict:
    any_hit = primary_hit = 0
    viol = conf_viol = leaks = abst = 0
    sum_ok = sum_tot = 0
    lats = []

    for c in eval_cases:
        t0 = time.perf_counter()
        rep = pipe.predict(c["facts_text"], query_date="2024-08-15", strip_verdict=False)
        lats.append((time.perf_counter() - t0) * 1000.0)

        gold = set(c["ground_truth"]["ipc_charges"])
        pred = set(rep.ipc_charges)
        if gold & pred:
            any_hit += 1
        if c["ground_truth"]["ipc_charges"][0] in pred:
            primary_hit += 1

        allowed = pipe.aligner.get_allowed_imprisonment_buckets(rep.ipc_charges)
        if rep.imprisonment_bucket not in allowed:
            viol += 1
        if any(b not in allowed for b in rep.sentence_prediction_set):
            conf_viol += 1
        for p in rep.retrieved_precedents:
            if p["decision_date"] >= "2024-08-15":
                leaks += 1
        abst += int(rep.abstain)

        src_norm = " ".join(c["facts_text"].lower().split())
        for s in rep.key_sentences:
            sum_tot += 1
            sum_ok += int(" ".join(s.lower().split()) in src_norm)

    n = max(1, len(eval_cases))
    lat_s = sorted(lats)
    return {
        "corpus_mode": name,
        "pool_size": len(pipe.case_base.raw_cases),
        "n_eval": len(eval_cases),
        "any_ipc_hit_pct": round(100.0 * any_hit / n, 1),
        "primary_ipc_hit_pct": round(100.0 * primary_hit / n, 1),
        "statutory_viol_pct": round(100.0 * viol / n, 1),
        "conformal_viol_pct": round(100.0 * conf_viol / n, 1),
        "temporal_leaks": leaks,
        "abstain_pct": round(100.0 * abst / n, 1),
        "verbatim_pct": round(100.0 * sum_ok / max(1, sum_tot), 1),
        "mean_latency_ms": round(sum(lats) / n, 1),
        "p95_latency_ms": round(lat_s[int(0.95 * len(lat_s)) - 1], 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-neural", action="store_true")
    parser.add_argument("--max-eval", type=int, default=100)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tr_path = os.path.join(base_dir, "data", "processed", "real_case_base_train.json")
    ev_path = os.path.join(base_dir, "data", "processed", "real_case_base_eval.json")
    seed_path = os.path.join(base_dir, "data", "seed_cases.json")

    with open(ev_path, "r", encoding="utf-8") as f:
        eval_cases = json.load(f)[: args.max_eval]

    configs = [
        ("50_curated_seeds", seed_path, None),
        ("real_sc_corpus_only", tr_path, None),
        ("real_sc_plus_50_seeds", seed_path, [tr_path]),
    ]
    rows = []
    for name, primary, extras in configs:
        print(f"\nEvaluating [{name}] on {len(eval_cases)} held-out real SC judgments...", flush=True)
        pipe = LegalJudgementPredictorPipeline(seed_cases_path=primary, extra_cases_paths=extras)
        if args.no_neural:
            pipe.neural_head.available = False
        res = eval_pool(name, eval_cases, pipe)
        rows.append(res)
        print(" ", res, flush=True)

    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    fields = list(rows[0].keys())
    with open(os.path.join(out_dir, "real_vs_seed_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    md = [
        f"# Real-to-Real Held-Out SC Judgment Scaling Benchmark ({len(eval_cases)} Real SC Cases)",
        "",
        "| Corpus Mode | Pool Size | Any-IPC Hit% | Primary-IPC Hit% | Viol% | Leaks | Abstain% | Verbatim% | Mean ms | P95 ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['corpus_mode']}` | {r['pool_size']} | **{r['any_ipc_hit_pct']}%** | "
            f"**{r['primary_ipc_hit_pct']}%** | **{r['statutory_viol_pct']}%** | {r['temporal_leaks']} | "
            f"{r['abstain_pct']}% | {r['verbatim_pct']}% | {r['mean_latency_ms']} | {r['p95_latency_ms']} |"
        )
    md_text = "\n".join(md) + "\n"
    with open(os.path.join(out_dir, "real_vs_seed_comparison.md"), "w", encoding="utf-8") as f:
        f.write(md_text)
    print("\n" + md_text)


if __name__ == "__main__":
    main()
