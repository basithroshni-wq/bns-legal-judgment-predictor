from typing import List, Dict, Tuple, Any

class LearnedRankFusion:
    """
    Stage 3 Supporting Component: Fuses the rankings produced by Personalized PageRank,
    Weisfeiler-Lehman Graph Kernels, and Optimal Transport using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, k_constant: int = 60, weights: Dict[str, float] = None):
        self.k_constant = k_constant
        self.weights = weights or {"ppr": 0.35, "wl": 0.35, "ot": 0.30}

    def fuse_rankings(
        self,
        ppr_scores: List[Tuple[str, float]],
        wl_scores: List[Tuple[str, float]],
        ot_scores: List[Tuple[str, float]],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Combines three independent non-cosine graph retrieval rankings into a unified top-k ranking.
        Returns sorted list of (case_id, fused_score).
        """
        rrf_scores: Dict[str, float] = {}

        # 1. Process PPR
        for rank, (cid, _) in enumerate(ppr_scores, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (self.weights["ppr"] / (self.k_constant + rank))

        # 2. Process WL
        for rank, (cid, _) in enumerate(wl_scores, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (self.weights["wl"] / (self.k_constant + rank))

        # 3. Process OT
        for rank, (cid, _) in enumerate(ot_scores, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (self.weights["ot"] / (self.k_constant + rank))

        # Normalize scores to [0, 1]
        sorted_cases = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        max_score = sorted_cases[0][1] if sorted_cases else 1.0

        normalized = [(cid, score / max_score) for cid, score in sorted_cases[:top_k]]
        return normalized
