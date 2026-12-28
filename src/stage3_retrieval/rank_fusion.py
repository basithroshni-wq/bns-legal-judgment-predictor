import json
import os
from typing import List, Dict, Tuple, Optional


class LearnedRankFusion:
    """
    Stage 3 Supporting Component: Fuses the rankings produced by Personalized PageRank,
    Weisfeiler-Lehman Graph Kernels, Optimal Transport, and optional BM25 lexical retrieval
    using weighted Reciprocal Rank Fusion (RRF). Automatically loads learned weights from
    `models/fusion_weights.json` when available.
    """
    def __init__(self, k_constant: int = 60, weights: Optional[Dict[str, float]] = None, weights_path: Optional[str] = None):
        self.k_constant = k_constant
        loaded_weights = None
        if weights is None:
            if weights_path is None:
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                weights_path = os.path.join(base_dir, "models", "fusion_weights.json")
            if os.path.exists(weights_path):
                try:
                    with open(weights_path, "r", encoding="utf-8") as f:
                        cand = json.load(f)
                    if isinstance(cand, dict) and {"ppr", "wl", "ot", "bm25"} <= set(cand.keys()):
                        loaded_weights = {k: float(cand[k]) for k in ("ppr", "wl", "ot", "bm25")}
                except Exception:
                    loaded_weights = None
        self.weights = weights or loaded_weights or {"ppr": 0.25, "wl": 0.25, "ot": 0.20, "bm25": 0.30}
        self.weights_source = "explicit" if weights else ("learned_file" if loaded_weights else "default")

    def fuse_rankings(
        self,
        ppr_scores: List[Tuple[str, float]],
        wl_scores: List[Tuple[str, float]],
        ot_scores: List[Tuple[str, float]],
        top_k: int = 5,
        bm25_scores: Optional[List[Tuple[str, float]]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Combines independent non-cosine graph (and optional BM25 lexical) retrieval rankings
        into a unified top-k ranking. Returns sorted list of (case_id, fused_score).
        """
        rrf_scores: Dict[str, float] = {}

        for rank, (cid, _) in enumerate(ppr_scores, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (self.weights.get("ppr", 0.35) / (self.k_constant + rank))

        for rank, (cid, _) in enumerate(wl_scores, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (self.weights.get("wl", 0.35) / (self.k_constant + rank))

        for rank, (cid, _) in enumerate(ot_scores, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (self.weights.get("ot", 0.30) / (self.k_constant + rank))

        if bm25_scores:
            bm25_w = self.weights.get("bm25", 0.25)
            for rank, (cid, raw_sim) in enumerate(bm25_scores, start=1):
                # Only reward cases with actual lexical overlap so zero-match docs don't distort rank
                if raw_sim > 0:
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (bm25_w / (self.k_constant + rank))

        sorted_cases = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        max_score = sorted_cases[0][1] if sorted_cases else 1.0

        return [(cid, score / max_score) for cid, score in sorted_cases[:top_k]]

    def compute_raw_support(
        self,
        fused_ranked: List[Tuple[str, float]],
        ppr_scores: List[Tuple[str, float]],
        wl_scores: List[Tuple[str, float]],
        ot_scores: List[Tuple[str, float]],
        bm25_scores: Optional[List[Tuple[str, float]]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Returns (case_id, raw_weighted_similarity) in [0, 1] without max-score inflation,
        so ConfidenceGate can truthfully abstain on weak out-of-distribution cases.
        """
        ppr_map = dict(ppr_scores)
        wl_map = dict(wl_scores)
        ot_map = dict(ot_scores)
        bm25_map = dict(bm25_scores or [])

        w_ppr = self.weights.get("ppr", 0.25)
        w_wl = self.weights.get("wl", 0.25)
        w_ot = self.weights.get("ot", 0.20)
        w_bm25 = self.weights.get("bm25", 0.30) if bm25_scores is not None else 0.0
        total_w = (w_ppr + w_wl + w_ot + w_bm25) or 1.0

        calibrated = []
        for cid, _ in fused_ranked:
            raw = (
                w_ppr * ppr_map.get(cid, 0.0)
                + w_wl * wl_map.get(cid, 0.0)
                + w_ot * ot_map.get(cid, 0.0)
                + w_bm25 * bm25_map.get(cid, 0.0)
            ) / total_w
            calibrated.append((cid, float(min(1.0, max(0.0, raw)))))
        return calibrated
