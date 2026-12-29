"""
Reproducible ablation suite for the BNS-Aware Statute-Constrained Legal Judgment Predictor.
Outputs results to stdout plus results/ablation_results.csv and results/ablation_results.md.

Usage (local CPU):
    python scripts/run_ablations.py

Usage (Colab / Kaggle GPU):
    python scripts/run_ablations.py --with-llm --model-id Qwen/Qwen2.5-3B-Instruct
"""
import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline
from src.stage1_understanding.llm_client import LLMProvider


def evaluate_config(
    name: str,
    cases: List[Dict[str, Any]],
    pipeline: LegalJudgementPredictorPipeline,
    use_bm25: bool = True,
) -> Dict[str, Any]:
    """Evaluates one pipeline configuration across the FIR dataset."""
    orig_bm25_fn = pipeline.bm25.compute_similarity
    if not use_bm25:
        pipeline.bm25.compute_similarity = lambda _q, precs: [(cid, 0.0) for cid, _, _ in precs]

    total_fields = correct_fields = 0
    in_seed_total = in_seed_hits = 0
    ood_total = ood_hits = 0
    raw_violations = constrained_violations = 0
    temporal_leaks = abstain_count = 0
    verified_spans = ungrounded_spans = 0
    latencies_ms: List[float] = []

    try:
        for case in cases:
            t0 = time.perf_counter()
            report = pipeline.predict(case["fir_text"], query_date=case["query_date"])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            ing = report.extracted_ingredients or {}
            exp = case["expected_facts"]
            for k, v in exp.items():
                if k == "offence_tags_contains":
                    tags = ing.get("offence_tags", [])
                    for req in v:
                        total_fields += 1
                        if req in tags:
                            correct_fields += 1
                else:
                    total_fields += 1
                    if ing.get(k) == v:
                        correct_fields += 1

            allowed = pipeline.aligner.get_allowed_imprisonment_buckets(report.ipc_charges)
            if report.imprisonment_bucket not in allowed:
                constrained_violations += 1

            # Check unconstrained top-precedent bucket against predicted section bounds
            # (simulates skipping StatuteConstraintMasker)
            if report.retrieved_precedents:
                raw_prec_bucket = report.retrieved_precedents[0].get("sentence_bucket", "1_3")
                if raw_prec_bucket not in allowed:
                    raw_violations += 1

            for p in report.retrieved_precedents:
                if p["decision_date"] >= case["query_date"]:
                    temporal_leaks += 1

            if report.abstain:
                abstain_count += 1

            g_stats = getattr(pipeline.validator, "last_grounding_stats", {})
            verified_spans += g_stats.get("verified", 0)
            ungrounded_spans += g_stats.get("ungrounded", 0)

            hit = any(c in report.ipc_charges for c in case["expected_ipc_any"])
            if case.get("in_seed_base", True):
                in_seed_total += 1
                in_seed_hits += int(hit)
            else:
                ood_total += 1
                ood_hits += int(hit)
    finally:
        pipeline.bm25.compute_similarity = orig_bm25_fn

    n = len(cases) or 1
    total_spans = verified_spans + ungrounded_spans
    return {
        "config": name,
        "field_acc_pct": round(100.0 * correct_fields / max(1, total_fields), 1),
        "field_acc": f"{correct_fields}/{total_fields}",
        "in_seed_hit_pct": round(100.0 * in_seed_hits / max(1, in_seed_total), 1),
        "in_seed_hit": f"{in_seed_hits}/{in_seed_total}",
        "ood_hit_pct": round(100.0 * ood_hits / max(1, ood_total), 1),
        "ood_hit": f"{ood_hits}/{ood_total}",
        "unconstrained_viol_pct": round(100.0 * raw_violations / n, 1),
        "constrained_viol_pct": round(100.0 * constrained_violations / n, 1),
        "temporal_leaks": temporal_leaks,
        "abstain_pct": round(100.0 * abstain_count / n, 1),
        "span_ground_pct": round(100.0 * verified_spans / total_spans, 1) if total_spans else 100.0,
        "mean_latency_ms": round(sum(latencies_ms) / n, 1),
    }


def write_reports(rows: List[Dict[str, Any]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "ablation_results.csv")
    md_path = os.path.join(out_dir, "ablation_results.md")

    fields = [
        "config", "field_acc", "field_acc_pct", "in_seed_hit", "in_seed_hit_pct",
        "ood_hit", "ood_hit_pct", "unconstrained_viol_pct", "constrained_viol_pct",
        "temporal_leaks", "abstain_pct", "span_ground_pct", "mean_latency_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Ablation Results",
        "",
        "| Configuration | Field Acc | In-Seed Hit | OOD Hit | Unconstrained Viol% | Constrained Viol% | Leaks | Abstain% | Span Ground% | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['config']}` | {r['field_acc']} ({r['field_acc_pct']}%) | "
            f"{r['in_seed_hit']} ({r['in_seed_hit_pct']}%) | "
            f"{r['ood_hit']} ({r['ood_hit_pct']}%) | "
            f"{r['unconstrained_viol_pct']}% | **{r['constrained_viol_pct']}%** | "
            f"{r['temporal_leaks']} | {r['abstain_pct']}% | {r['span_ground_pct']}% | {r['mean_latency_ms']} |"
        )
    md_content = "\n".join(lines) + "\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print("\n" + md_content)
    print(f"Saved: {csv_path} and {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Run BNS Legal Judgment Predictor ablations.")
    parser.add_argument("--dataset", default="data/eval_firs_20.json")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--with-llm", action="store_true", help="Include LLM-only and Hybrid LLM+Lexicon runs")
    parser.add_argument("--with-neural", action="store_true", help="Include live InLegalBERT+Graph+BM25 row if weights exist")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-3B-Instruct")
    args = parser.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        cases = json.load(f)

    rows: List[Dict[str, Any]] = []

    print(f"Running ablations on {len(cases)} FIRs from {args.dataset}...")
    offline_pipe = LegalJudgementPredictorPipeline()
    orig_neural_avail = offline_pipe.neural_head.available
    offline_pipe.neural_head.available = False
    rows.append(evaluate_config("lexicon_graph_only", cases, offline_pipe, use_bm25=False))
    rows.append(evaluate_config("lexicon_hybrid_bm25_graph", cases, offline_pipe, use_bm25=True))
    offline_pipe.neural_head.available = orig_neural_avail

    if args.with_neural:
        if offline_pipe.neural_head.available:
            rows.append(evaluate_config("neuro_symbolic_full (InLegalBERT+Graph+BM25+Mask)", cases, offline_pipe, use_bm25=True))
        else:
            print("Skipping --with-neural: models/inlegalbert_charges weights not found or torch unavailable.")

    if args.with_llm:
        print(f"Loading {args.model_id} (4-bit if CUDA available)...", flush=True)
        llm_fn, status = LLMProvider.load_huggingface_safe(
            model_id=args.model_id, load_in_4bit=True, max_new_tokens=450
        )
        print("LLM status:", status, flush=True)
        if llm_fn is not None:
            llm_only_pipe = LegalJudgementPredictorPipeline(llm_callable=llm_fn, merge_strategy="llm_only")
            rows.append(evaluate_config(f"llm_only ({args.model_id.split('/')[-1]})", cases, llm_only_pipe, use_bm25=True))

            hybrid_pipe = LegalJudgementPredictorPipeline(llm_callable=llm_fn, merge_strategy="hybrid")
            rows.append(evaluate_config(f"hybrid_fusion ({args.model_id.split('/')[-1]})", cases, hybrid_pipe, use_bm25=True))
        else:
            print(f"Skipping LLM ablations: {status.get('error')}")

    write_reports(rows, args.out_dir)


if __name__ == "__main__":
    main()
