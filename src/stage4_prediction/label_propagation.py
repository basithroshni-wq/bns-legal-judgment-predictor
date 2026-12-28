from typing import List, Dict, Tuple, Any
from collections import defaultdict
from src.stage2_graph.case_base_kg import CaseBaseLegalKG

class LabelPropagation:
    """
    Stage 4 Supporting Component: Propagates legal outcome labels (charges, sentences, fines)
    from the top-k retrieved precedent graph neighbours using similarity-weighted voting.
    """
    def __init__(self, case_base: CaseBaseLegalKG):
        self.case_base = case_base

    def propagate_outcomes(self, top_precedents: List[Tuple[str, float]]) -> Dict[str, Any]:
        """
        Aggregates outcomes from top-k precedent cases.
        """
        charge_votes: Dict[str, float] = defaultdict(float)
        sentence_votes: Dict[str, float] = defaultdict(float)
        fine_votes: Dict[str, float] = defaultdict(float)

        # Ignore weak filler neighbours forced in by top_k when a strong match dominates
        top_sim = top_precedents[0][1] if top_precedents else 0.0
        effective_precedents = [
            (cid, score) for cid, score in top_precedents
            if top_sim <= 0 or score >= 0.35 * top_sim
        ] or top_precedents
        total_weight = sum(score for _, score in effective_precedents) or 1.0

        for cid, score in effective_precedents:
            outcome = self.case_base.reveal_outcome(cid)
            weight = score / total_weight

            # Accumulate charge votes
            for ch in outcome.get("ipc_charges", []):
                charge_votes[ch] += weight

            # Accumulate sentence bucket votes
            s_bucket = outcome.get("imprisonment_bucket", "1_3")
            sentence_votes[s_bucket] += weight

            # Accumulate fine bucket votes
            f_bucket = outcome.get("fine_bucket", "under_10k")
            fine_votes[f_bucket] += weight

        # Filter charges that receive >= 0.25 weighted consensus
        selected_charges = [ch for ch, v in sorted(charge_votes.items(), key=lambda x: x[1], reverse=True) if v >= 0.25]
        if not selected_charges and charge_votes:
            selected_charges = [sorted(charge_votes.items(), key=lambda x: x[1], reverse=True)[0][0]]

        best_sentence_bucket = max(sentence_votes.items(), key=lambda x: x[1])[0] if sentence_votes else "1_3"
        best_fine_bucket = max(fine_votes.items(), key=lambda x: x[1])[0] if fine_votes else "10k_50k"

        return {
            "predicted_ipc": selected_charges,
            "sentence_bucket": best_sentence_bucket,
            "fine_bucket": best_fine_bucket,
            "charge_distribution": dict(charge_votes),
            "sentence_distribution": dict(sentence_votes)
        }
