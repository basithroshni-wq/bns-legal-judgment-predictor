"""
Optimizes PPR / WL / OT / BM25 rank-fusion weights via grid search on an evaluation
JSON (or held-out validation split) and writes `models/fusion_weights.json`,
which `LearnedRankFusion` auto-loads when present.

Usage:
    python scripts/train_rank_fusion.py --dataset data/eval_firs_20.json
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/eval_firs_20.json")
    parser.add_argument("--out", default="models/fusion_weights.json")
    args = parser.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        cases = json.load(f)

    pipe = LegalJudgementPredictorPipeline()

    # Precompute all 4 retrieval rankings once per case (fast!)
    cached = []
    for c in cases:
        ing = pipe.validator.validate(c["fir_text"], pipe.extractor.extract(c["fir_text"]))[0]
        g = pipe.builder.build_query_graph(ing)
        precs = pipe.case_base.get_admissible_precedents(c["query_date"])
        cached.append((
            c,
            pipe.ppr.compute_similarity(ing.model_dump(), precs),
            pipe.wl_kernel.compute_similarity(g, precs),
            pipe.ot.compute_similarity(g, precs),
            pipe.bm25.compute_similarity(c["fir_text"], precs),
        ))

    best_score = -1.0
    best_weights = {"ppr": 0.25, "wl": 0.25, "ot": 0.20, "bm25": 0.30}

    grid = [0.10, 0.20, 0.30, 0.40]
    for wp, ww, wo, wb in itertools.product(grid, repeat=4):
        s = wp + ww + wo + wb
        w = {"ppr": wp / s, "wl": ww / s, "ot": wo / s, "bm25": wb / s}
        pipe.fusion.weights = w
        hit_sum = 0.0
        for c, sp, sw, so, sb in cached:
            fused = pipe.fusion.fuse_rankings(sp, sw, so, top_k=4, bm25_scores=sb)
            cal = pipe.fusion.compute_raw_support(fused, sp, sw, so, bm25_scores=sb)
            prop = pipe.label_prop.propagate_outcomes(cal)
            if any(sec in prop["predicted_ipc"] for sec in c["expected_ipc_any"]):
                hit_sum += 1.0
            # Reward higher margin for top match
            hit_sum += 0.1 * (cal[0][1] if cal else 0.0)
        if hit_sum > best_score:
            best_score = hit_sum
            best_weights = {k: round(v, 4) for k, v in w.items()}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(best_weights, f, indent=2)
    print(f"Learned fusion weights (obj={best_score:.3f}): {best_weights} -> {args.out}")


if __name__ == "__main__":
    main()
