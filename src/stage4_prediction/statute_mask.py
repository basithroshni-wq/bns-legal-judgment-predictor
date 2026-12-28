from typing import List, Dict, Any, Tuple
from src.core.ipc_bns_aligner import IPC_BNS_Aligner, BUCKET_RANGES

class StatuteConstraintMasker:
    """
    Stage 4 Component: Neuro-symbolic statute constraint filter.
    Enforces a strict mathematical guarantee of ZERO statutory violations
    by masking out any sentence bucket falling outside legal limits.
    """
    def __init__(self, aligner: IPC_BNS_Aligner):
        self.aligner = aligner

    def mask_and_constrain(self, predicted_ipc: List[str], raw_bucket: str) -> Dict[str, Any]:
        """
        Validates the sentence bucket against governing statutory bounds.
        Corrects illegal violations and returns clean legal metadata.
        """
        allowed_buckets = self.aligner.get_allowed_imprisonment_buckets(predicted_ipc)
        bounds = self.aligner.get_aggregate_bounds(predicted_ipc)
        bns_charges = self.aligner.map_ipc_to_bns(predicted_ipc)

        charge_titles = []
        for ch in predicted_ipc:
            info = self.aligner.get_by_ipc(ch)
            if info:
                charge_titles.append(f"{info.title} (IPC {ch} / BNS {info.bns})")

        corrected = False
        final_bucket = raw_bucket
        if raw_bucket not in allowed_buckets:
            corrected = True
            # Find the legally permissible bucket whose interval midpoint is closest
            raw_mid = sum(BUCKET_RANGES.get(raw_bucket, (1, 3))) / 2.0
            best_dist = float("inf")
            best_allowed = allowed_buckets[0]
            for b in allowed_buckets:
                b_mid = sum(BUCKET_RANGES[b]) / 2.0
                dist = abs(b_mid - raw_mid)
                if dist < best_dist:
                    best_dist = dist
                    best_allowed = b
            final_bucket = best_allowed

        min_y = bounds["min_years"]
        max_y = bounds["max_years"]
        range_str = f"{min_y} to {max_y} years" if max_y < 99 else f"Minimum {min_y} years up to Life Imprisonment"
        if bounds.get("death_penalty") and "death" in allowed_buckets:
            range_str += " or Death Penalty"

        return {
            "final_imprisonment_bucket": final_bucket,
            "was_statutory_violation_corrected": corrected,
            "allowed_buckets": allowed_buckets,
            "bns_charges": bns_charges,
            "charge_titles": charge_titles,
            "imprisonment_range_str": range_str,
            "min_years": min_y,
            "max_years": max_y,
            "cognizable": bounds["cognizable"],
            "bailable": bounds["bailable"],
            "court_tier": bounds["court_tier"],
            "community_service": bounds["community_service"]
        }
