import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline
from src.stage1_understanding.llm_client import LLMProvider


def run_eval(dataset_path: str = None, mode: str = "offline", model_id: str = "Qwen/Qwen2.5-3B-Instruct"):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eval_path = dataset_path or os.path.join(base_dir, "data", "eval_firs_20.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    llm_fn = None
    merge_strategy = "hybrid"
    if mode in {"hybrid", "llm_only"}:
        llm_fn, status = LLMProvider.load_huggingface_safe(
            model_id=model_id, load_in_4bit=True, max_new_tokens=450
        )
        print("LLM status:", status, flush=True)
        merge_strategy = mode

    pipeline = LegalJudgementPredictorPipeline(llm_callable=llm_fn, merge_strategy=merge_strategy)

    total_fields = 0
    correct_fields = 0
    statutory_violations = 0
    temporal_leaks = 0
    abstain_count = 0
    in_seed_total = 0
    in_seed_charge_hits = 0
    ood_total = 0
    ood_charge_hits = 0
    latencies_ms = []

    print(f"\nMode={mode} | Precedents={len(pipeline.case_base.raw_cases)} | Cases={len(cases)}")
    print(f"\n{'ID':<7} {'Src':<8} {'Facts':<7} {'Pred IPC':<20} {'Bucket':<8} {'Conf':<6} {'Abst':<5} {'StatOK':<6} {'Hit':<5} {'Scenario'}")
    print("-" * 124)

    for case in cases:
        t0 = time.perf_counter()
        report = pipeline.predict(case["fir_text"], query_date=case["query_date"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        ing = report.extracted_ingredients or {}
        exp = case["expected_facts"]

        case_total = 0
        case_correct = 0
        mismatches = []
        for k, v in exp.items():
            if k == "offence_tags_contains":
                tags = ing.get("offence_tags", [])
                for req_tag in v:
                    case_total += 1
                    if req_tag in tags:
                        case_correct += 1
                    else:
                        mismatches.append(f"missing tag {req_tag}")
            else:
                case_total += 1
                if ing.get(k) == v:
                    case_correct += 1
                else:
                    mismatches.append(f"{k}={ing.get(k)} (exp {v})")

        total_fields += case_total
        correct_fields += case_correct

        allowed = pipeline.aligner.get_allowed_imprisonment_buckets(report.ipc_charges)
        stat_ok = report.imprisonment_bucket in allowed
        if not stat_ok:
            statutory_violations += 1

        for p in report.retrieved_precedents:
            if p["decision_date"] >= case["query_date"]:
                temporal_leaks += 1

        if report.abstain:
            abstain_count += 1

        charge_hit = any(c in report.ipc_charges for c in case["expected_ipc_any"])
        if case["in_seed_base"]:
            in_seed_total += 1
            if charge_hit:
                in_seed_charge_hits += 1
        else:
            ood_total += 1
            if charge_hit:
                ood_charge_hits += 1

        print(
            f"{case['fir_id']:<7} {report.extractor_used[:8]:<8} {case_correct}/{case_total:<5} "
            f"{','.join(report.ipc_charges):<20} {report.imprisonment_bucket:<8} "
            f"{report.confidence_score:<6.2f} {str(report.abstain):<5} {str(stat_ok):<6} "
            f"{str(charge_hit):<5} {case['scenario']}"
        )
        if mismatches:
            print(f"        -> Fact diffs: {'; '.join(mismatches)}")

    print("\n" + "=" * 72)
    print(f"20 DETAILED FIR BENCHMARK SUMMARY ({mode.upper()})")
    print("=" * 72)
    print(f"Field-Level Extraction Accuracy : {correct_fields}/{total_fields} ({100.0 * correct_fields / max(1, total_fields):.1f}%)")
    print(f"In-Seed Charge Hit Rate         : {in_seed_charge_hits}/{in_seed_total} ({100.0 * in_seed_charge_hits / max(1, in_seed_total):.1f}%)")
    print(f"Out-of-Distribution Charge Hit  : {ood_charge_hits}/{ood_total} ({100.0 * ood_charge_hits / max(1, ood_total):.1f}%)")
    print(f"Statutory Violation Rate        : {statutory_violations}/{len(cases)} ({100.0 * statutory_violations / len(cases):.1f}%)")
    print(f"Temporal Leakage Count          : {temporal_leaks}")
    print(f"Abstention Rate (Needs Review)  : {abstain_count}/{len(cases)} ({100.0 * abstain_count / len(cases):.1f}%)")
    print(f"Mean / Max Latency              : {sum(latencies_ms)/len(latencies_ms):.1f} ms / {max(latencies_ms):.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--mode", choices=["offline", "hybrid", "llm_only"], default="offline")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-3B-Instruct")
    args = parser.parse_args()
    run_eval(dataset_path=args.dataset, mode=args.mode, model_id=args.model_id)
