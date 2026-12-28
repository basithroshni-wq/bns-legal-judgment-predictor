"""
Real Split Conformal Calibration on the precedent corpus (`data/seed_cases.json`)
using strict Leave-One-Out (LOO) graph+BM25 retrieval and 2-fold cross-fitting
for out-of-sample coverage & reliability evaluation.

Writes:
  - `models/conformal_params.json`         (calibrated at target_coverage=0.90)
  - `results/conformal_calibration.json`   (coverage curve, set sizes, ECE bins)

Usage:
    python scripts/calibrate_conformal.py
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.ipc_bns_aligner import IPC_BNS_Aligner
from src.core.schema import LegalIngredients
from src.stage2_graph.case_base_kg import CaseBaseLegalKG
from src.stage2_graph.graph_builder import GraphBuilder
from src.stage3_retrieval.bm25_similarity import BM25Similarity
from src.stage3_retrieval.optimal_transport import OptimalTransportGraphSimilarity
from src.stage3_retrieval.pagerank_similarity import PersonalizedPageRankSimilarity
from src.stage3_retrieval.rank_fusion import LearnedRankFusion
from src.stage3_retrieval.wl_kernel import WeisfeilerLehmanGraphKernel
from src.stage4_prediction.conformal import SplitConformalCalibrator
from src.stage4_prediction.label_propagation import LabelPropagation
from src.stage4_prediction.statute_mask import StatuteConstraintMasker


def collect_loo_predictions(seed_cases_path: str, top_k: int = 4) -> Tuple[List[Dict[str, float]], List[str], List[List[str]], List[Dict]]:
    aligner = IPC_BNS_Aligner()
    builder = GraphBuilder()
    case_base = CaseBaseLegalKG(seed_cases_path)
    ppr = PersonalizedPageRankSimilarity()
    wl = WeisfeilerLehmanGraphKernel(iterations=2)
    ot = OptimalTransportGraphSimilarity(alpha=0.5)
    bm25 = BM25Similarity()
    fusion = LearnedRankFusion()
    label_prop = LabelPropagation(case_base)
    masker = StatuteConstraintMasker(aligner)

    all_precs = case_base.get_admissible_precedents(query_date="2099-12-31")
    probs_list: List[Dict[str, float]] = []
    true_list: List[str] = []
    allowed_list: List[List[str]] = []
    case_records: List[Dict] = []

    for case in case_base.raw_cases:
        cid = case["case_id"]
        # Strictly leave this case out of the retrieval index
        pool = [p for p in all_precs if p[0] != cid]
        ing = LegalIngredients(**case["ingredients"])
        q_graph = builder.build_query_graph(ing)

        s_ppr = ppr.compute_similarity(ing.model_dump(), pool)
        s_wl = wl.compute_similarity(q_graph, pool)
        s_ot = ot.compute_similarity(q_graph, pool)
        s_bm25 = bm25.compute_similarity(case["facts_text"], pool)
        fused = fusion.fuse_rankings(s_ppr, s_wl, s_ot, top_k=top_k, bm25_scores=s_bm25)
        calibrated = fusion.compute_raw_support(fused, s_ppr, s_wl, s_ot, bm25_scores=s_bm25)

        prop = label_prop.propagate_outcomes(calibrated)
        statute_res = masker.mask_and_constrain(prop["predicted_ipc"], prop["sentence_bucket"])

        sent_dist = dict(prop.get("sentence_distribution", {}))
        true_bucket = str(case["ground_truth"]["imprisonment_bucket"])
        allowed = list(statute_res["allowed_buckets"])

        probs_list.append(sent_dist)
        true_list.append(true_bucket)
        allowed_list.append(allowed)
        case_records.append({
            "case_id": cid,
            "true_bucket": true_bucket,
            "pred_bucket": statute_res["final_imprisonment_bucket"],
            "allowed_buckets": allowed,
        })

    return probs_list, true_list, allowed_list, case_records


def compute_reliability_bins(
    probs_list: List[Dict[str, float]],
    true_list: List[str],
    n_bins: int = 5,
) -> Tuple[List[Dict], float]:
    top_confs: List[float] = []
    top_correct: List[float] = []
    for probs, y_true in zip(probs_list, true_list):
        total = sum(max(0.0, float(v)) for v in probs.values()) or 1.0
        norm = {k: max(0.0, float(v)) / total for k, v in probs.items()}
        if not norm:
            continue
        top_b, top_c = max(norm.items(), key=lambda kv: kv[1])
        top_confs.append(top_c)
        top_correct.append(1.0 if top_b == y_true else 0.0)

    n = len(top_confs)
    bins = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(top_confs) if lo <= c < (hi if b < n_bins - 1 else 1.01)]
        if not idxs:
            bins.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "mean_conf": round((lo + hi) / 2.0, 4),
                "accuracy": None,
                "count": 0,
            })
            continue
        avg_c = sum(top_confs[i] for i in idxs) / len(idxs)
        avg_a = sum(top_correct[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / max(1, n)) * abs(avg_a - avg_c)
        bins.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "mean_conf": round(avg_c, 4),
            "accuracy": round(avg_a, 4),
            "count": len(idxs),
        })
    return bins, round(ece, 4)


def crossfit_eval(
    probs_list: List[Dict[str, float]],
    true_list: List[str],
    allowed_list: List[List[str]],
    target: float,
) -> Dict[str, float]:
    """2-fold cross-fitted out-of-sample split conformal evaluation (even vs odd indices)."""
    n = len(true_list)
    covered = 0
    total_size = 0
    abstained = 0
    q_hats = []
    illegal_count = 0

    for fold in (0, 1):
        cal_idx = [i for i in range(n) if i % 2 == fold]
        ev_idx = [i for i in range(n) if i % 2 != fold]
        cal = SplitConformalCalibrator(target_coverage=target)
        q_hat = cal.fit([probs_list[i] for i in cal_idx], [true_list[i] for i in cal_idx])
        q_hats.append(q_hat)
        for i in ev_idx:
            pset, _, abst = cal.predict_set(probs_list[i], allowed_buckets=allowed_list[i])
            if true_list[i] in pset:
                covered += 1
            if any(b not in allowed_list[i] for b in pset):
                illegal_count += 1
            total_size += len(pset)
            abstained += int(abst)

    return {
        "target_coverage": round(target, 2),
        "empirical_coverage": round(covered / max(1, n), 4),
        "mean_set_size": round(total_size / max(1, n), 3),
        "abstain_rate": round(abstained / max(1, n), 4),
        "mean_q_hat": round(sum(q_hats) / len(q_hats), 4),
        "illegal_bucket_violations": illegal_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-cases", default="data/seed_cases.json")
    parser.add_argument("--params-out", default="models/conformal_params.json")
    parser.add_argument("--report-out", default="results/conformal_calibration.json")
    parser.add_argument("--target", type=float, default=0.90)
    args = parser.parse_args()

    probs_list, true_list, allowed_list, records = collect_loo_predictions(args.seed_cases)
    n = len(true_list)
    top1_acc = sum(1 for r in records if r["true_bucket"] == r["pred_bucket"]) / max(1, n)

    targets = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    curve = [crossfit_eval(probs_list, true_list, allowed_list, t) for t in targets]
    rel_bins, ece = compute_reliability_bins(probs_list, true_list, n_bins=5)

    # Fit & save final deployment calibrator at target=0.90 on all LOO residuals
    final_cal = SplitConformalCalibrator(target_coverage=args.target, params_path=args.params_out)
    final_q_hat = final_cal.fit(probs_list, true_list)
    final_cal.save(args.params_out)

    os.makedirs(os.path.dirname(args.report_out), exist_ok=True)
    report = {
        "evaluation_scheme": "leave_one_out_seed_cases_2fold_crossfit",
        "n_cases": n,
        "target_coverage": args.target,
        "final_q_hat": round(final_q_hat, 4),
        "top1_sentence_bucket_acc": round(top1_acc, 4),
        "ece_5bin": ece,
        "coverage_curve": curve,
        "reliability_bins": rel_bins,
        "params_path": args.params_out,
    }
    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Calibrated SplitConformalCalibrator on {n} LOO precedent cases (2-fold cross-fit):")
    print(f"  top1_acc={top1_acc:.4f} | ECE(5-bin)={ece:.4f} | final q_hat@{args.target:.2f}={final_q_hat:.4f}")
    for row in curve:
        print(
            f"  target={row['target_coverage']:.2f} -> emp={row['empirical_coverage']:.4f} | "
            f"set_size={row['mean_set_size']:.3f} | abstain={row['abstain_rate']:.4f} | "
            f"illegal={row['illegal_bucket_violations']}"
        )
    print(f"Saved params -> {args.params_out}")
    print(f"Saved report -> {args.report_out}")


if __name__ == "__main__":
    main()
