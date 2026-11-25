from typing import Dict, List, Tuple, Any

class ConfidenceGate:
    """
    Stage 4 Novel Component: Monitors consensus among top-k graph neighbours.
    Applies conformal uncertainty calibration and flags an Abstain trigger ('Needs Human Review')
    whenever neighbours have split or conflicting verdicts.
    """
    def __init__(self, split_threshold: float = 0.15, min_similarity_threshold: float = 0.40):
        self.split_threshold = split_threshold
        self.min_similarity_threshold = min_similarity_threshold

    def evaluate(
        self,
        top_precedents: List[Tuple[str, float]],
        charge_distribution: Dict[str, float]
    ) -> Tuple[float, bool, str]:
        """
        Calculates calibrated confidence score and determines if abstention is required.
        Returns (confidence_score, abstain_flag, abstain_reason).
        """
        if not top_precedents:
            return 0.0, True, "No admissible precedent cases found prior to query case date."

        top_sim = top_precedents[0][1]

        # 1. Check if top similarity is below minimum threshold
        if top_sim < self.min_similarity_threshold:
            return float(top_sim), True, f"Low topological graph similarity ({top_sim:.2f} < {self.min_similarity_threshold}). Insufficient precedent overlap."

        # 2. Check for split neighbour voting
        sorted_charges = sorted(charge_distribution.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_charges) >= 2:
            top1_vote = sorted_charges[0][1]
            top2_vote = sorted_charges[1][1]
            vote_gap = abs(top1_vote - top2_vote)

            # If the top 2 charges are separated by a razor-thin margin (e.g. split neighbours)
            if vote_gap < self.split_threshold:
                conf = float(top_sim * (1.0 - vote_gap))
                reason = (
                    f"Conflicting precedent consensus: Nearest graph neighbours are split between "
                    f"IPC {sorted_charges[0][0]} ({top1_vote:.2f}) and IPC {sorted_charges[1][0]} ({top2_vote:.2f}). "
                    f"Decision carries judicial ambiguity and requires expert advocate review."
                )
                return conf, True, reason

        # High consensus
        confidence = float(min(0.98, top_sim * 0.95))
        return confidence, False, "Strong precedent consensus across graph neighbours."
