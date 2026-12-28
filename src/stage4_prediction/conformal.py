import json
import math
import os
from typing import Dict, List, Optional, Tuple


class SplitConformalCalibrator:
    """
    Stage 4 Calibrated Uncertainty Layer: Split Conformal Prediction over ordinal
    imprisonment buckets. Produces prediction sets guaranteed to contain the true
    outcome with empirical coverage >= target_coverage (e.g., 90%) on exchangeable data,
    strictly masked to statutorily permissible buckets (0% illegal recommendations).
    """

    def __init__(self, target_coverage: float = 0.90, max_set_size_before_abstain: int = 3, params_path: Optional[str] = None):
        self.target_coverage = float(target_coverage)
        self.max_set_size_before_abstain = int(max_set_size_before_abstain)
        self.q_hat: float = 0.75  # Conservative uncalibrated default until fit()/load()
        self.is_calibrated: bool = False

        if params_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            params_path = os.path.join(base_dir, "models", "conformal_params.json")
        self.params_path = params_path
        if os.path.exists(params_path):
            self.load(params_path)

    def fit(self, cal_bucket_probs: List[Dict[str, float]], cal_true_buckets: List[str]) -> float:
        """
        Computes the exact finite-sample split conformal quantile q_hat over
        non-conformity scores s_i = 1 - p(y_i | x_i).
        """
        scores: List[float] = []
        for probs, y_true in zip(cal_bucket_probs, cal_true_buckets):
            total = sum(max(0.0, float(v)) for v in probs.values()) or 1.0
            p_true = max(0.0, float(probs.get(y_true, 0.0))) / total
            scores.append(1.0 - p_true)

        n = len(scores)
        if n == 0:
            self.is_calibrated = False
            return self.q_hat

        scores.sort()
        level = min(1.0, math.ceil((n + 1) * self.target_coverage) / n)
        idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
        self.q_hat = float(scores[idx])
        self.is_calibrated = True
        return self.q_hat

    def predict_set(
        self,
        bucket_probs: Dict[str, float],
        allowed_buckets: Optional[List[str]] = None,
    ) -> Tuple[List[str], float, bool]:
        """
        Returns (statute_constrained_prediction_set, q_hat, should_abstain).
        Always masks out any bucket violating IPC/BNS statutory limits.
        """
        if not bucket_probs:
            fallback = allowed_buckets[:1] if allowed_buckets else ["1_3"]
            return fallback, self.q_hat, True

        # Restrict & renormalize probability mass strictly over allowed statutory buckets
        filtered = {
            b: max(0.0, float(p))
            for b, p in bucket_probs.items()
            if (allowed_buckets is None or b in allowed_buckets)
        }
        if allowed_buckets is not None:
            for b in allowed_buckets:
                filtered.setdefault(b, 0.0)
        if not filtered and allowed_buckets:
            return allowed_buckets[:1], self.q_hat, True

        total = sum(filtered.values()) or 1.0
        norm = {b: p / total for b, p in filtered.items()}
        cutoff = max(0.0, 1.0 - self.q_hat)

        pred_set = [b for b, p in sorted(norm.items(), key=lambda kv: kv[1], reverse=True) if p >= cutoff]
        if not pred_set:
            pred_set = [max(norm.items(), key=lambda kv: kv[1])[0]]

        should_abstain = len(pred_set) > self.max_set_size_before_abstain
        return pred_set, self.q_hat, should_abstain

    def evaluate_coverage(
        self,
        test_bucket_probs: List[Dict[str, float]],
        test_true_buckets: List[str],
        test_allowed: Optional[List[List[str]]] = None,
    ) -> Dict[str, float]:
        """Computes empirical coverage, mean set size, abstention rate, and top-1 ECE."""
        n = len(test_true_buckets)
        if n == 0:
            return {"coverage": 0.0, "mean_set_size": 0.0, "abstain_rate": 0.0, "ece": 0.0}

        covered = 0
        total_size = 0
        abstained = 0
        top_confs: List[float] = []
        top_correct: List[float] = []

        for i, (probs, y_true) in enumerate(zip(test_bucket_probs, test_true_buckets)):
            allowed = test_allowed[i] if test_allowed else None
            pset, _, abst = self.predict_set(probs, allowed_buckets=allowed)
            if y_true in pset:
                covered += 1
            total_size += len(pset)
            abstained += int(abst)

            total_p = sum(max(0.0, float(v)) for v in probs.values()) or 1.0
            norm = {k: max(0.0, float(v)) / total_p for k, v in probs.items()}
            top_b, top_c = max(norm.items(), key=lambda kv: kv[1])
            top_confs.append(top_c)
            top_correct.append(1.0 if top_b == y_true else 0.0)

        # 5-bin Expected Calibration Error (ECE)
        ece = 0.0
        for b in range(5):
            lo, hi = b / 5.0, (b + 1) / 5.0
            idxs = [j for j, c in enumerate(top_confs) if lo <= c < (hi if b < 4 else 1.01)]
            if not idxs:
                continue
            avg_c = sum(top_confs[j] for j in idxs) / len(idxs)
            avg_a = sum(top_correct[j] for j in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_a - avg_c)

        return {
            "coverage": round(covered / n, 4),
            "mean_set_size": round(total_size / n, 3),
            "abstain_rate": round(abstained / n, 4),
            "ece": round(ece, 4),
        }

    def save(self, path: Optional[str] = None) -> None:
        out = path or self.params_path
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "target_coverage": self.target_coverage,
                    "q_hat": self.q_hat,
                    "max_set_size_before_abstain": self.max_set_size_before_abstain,
                },
                f,
                indent=2,
            )

    def load(self, path: Optional[str] = None) -> None:
        src = path or self.params_path
        with open(src, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.target_coverage = float(data.get("target_coverage", self.target_coverage))
        self.q_hat = float(data.get("q_hat", self.q_hat))
        self.max_set_size_before_abstain = int(data.get("max_set_size_before_abstain", self.max_set_size_before_abstain))
        self.is_calibrated = True
