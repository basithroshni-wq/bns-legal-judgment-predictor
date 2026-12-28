import json
import os
from typing import Dict, List, Optional, Tuple


class NeuralChargeHead:
    """
    Optional inference wrapper for a fine-tuned InLegalBERT / InCaseLawBERT
    multi-label IPC charge classifier stored at `models/inlegalbert_charges/`.
    Gracefully stays inactive when weights or torch/transformers are not installed.
    """

    def __init__(self, model_dir: Optional[str] = None, threshold: float = 0.40):
        if model_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            model_dir = os.path.join(base_dir, "models", "inlegalbert_charges")
        self.model_dir = model_dir
        self.threshold = threshold
        self.available = False
        self.labels: List[str] = []
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._try_load()

    def _try_load(self) -> None:
        meta_path = os.path.join(self.model_dir, "labels.json")
        if not os.path.exists(meta_path):
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            with open(meta_path, "r", encoding="utf-8") as f:
                self.labels = json.load(f)
            thr_path = os.path.join(self.model_dir, "threshold.json")
            if os.path.exists(thr_path):
                with open(thr_path, "r", encoding="utf-8") as f:
                    self.threshold = float(json.load(f).get("threshold", self.threshold))
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device).eval()
            self.available = True
        except Exception:
            self.available = False

    def predict_proba(self, text: str) -> Dict[str, float]:
        """Returns {ipc_section: probability} for all trained labels, or {} if unavailable."""
        if not self.available or self._model is None or self._tokenizer is None:
            return {}
        import torch

        inputs = self._tokenizer(
            text[:2500], return_tensors="pt", truncation=True, max_length=512
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.sigmoid(logits).detach().cpu().tolist()
        return {label: float(p) for label, p in zip(self.labels, probs)}

    def predict_charges(self, text: str, top_k: int = 4) -> List[Tuple[str, float]]:
        """Returns top predicted (ipc_section, prob) pairs exceeding threshold."""
        probs = self.predict_proba(text)
        if not probs:
            return []
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        selected = [(lbl, p) for lbl, p in ranked if p >= self.threshold][:top_k]
        return selected if selected else ranked[:1]
