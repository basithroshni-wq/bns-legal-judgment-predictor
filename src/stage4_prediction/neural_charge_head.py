import json
import os
from typing import Dict, List, Optional, Tuple


class NeuralChargeHead:
    """
    Optional inference wrapper for a fine-tuned InLegalBERT / InCaseLawBERT
    multi-label IPC charge classifier stored at `models/inlegalbert_charges/`.
    Supports decoding `IL-TUR/lsi` integer statute IDs into IPC codes via
    `label_map_ipc.json` when present.
    Gracefully stays inactive when weights or torch/transformers are not installed.
    """

    def __init__(self, model_dir: Optional[str] = None, threshold: float = 0.40):
        if model_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            model_dir = os.path.join(base_dir, "models", "inlegalbert_charges")
        self.model_dir = model_dir
        self.threshold = threshold
        self.available = False
        self.load_error: Optional[str] = None
        self.labels: List[str] = []
        self.label_map_ipc: Dict[str, str] = {}
        self.temperature: float = 1.0
        self.platt_a: Optional[float] = None
        self.platt_b: float = 0.0
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._try_load()

    def _load_metadata(self) -> bool:
        meta_path = os.path.join(self.model_dir, "labels.json")
        if not os.path.exists(meta_path):
            return False
        with open(meta_path, "r", encoding="utf-8") as f:
            self.labels = [str(x) for x in json.load(f)]
        thr_path = os.path.join(self.model_dir, "threshold.json")
        if os.path.exists(thr_path):
            with open(thr_path, "r", encoding="utf-8") as f:
                self.threshold = float(json.load(f).get("threshold", self.threshold))
        lmap_path = os.path.join(self.model_dir, "label_map_ipc.json")
        if os.path.exists(lmap_path):
            with open(lmap_path, "r", encoding="utf-8") as f:
                raw_map = json.load(f)
            self.label_map_ipc = {
                str(k): (str(v["ipc"]) if isinstance(v, dict) and "ipc" in v else str(v))
                for k, v in raw_map.items()
                if v is not None
            }
        temp_path = os.path.join(self.model_dir, "temperature.json")
        if os.path.exists(temp_path):
            with open(temp_path, "r", encoding="utf-8") as f:
                tdata = json.load(f)
            if "platt_a" in tdata and "platt_b" in tdata:
                self.platt_a = float(tdata["platt_a"])
                self.platt_b = float(tdata["platt_b"])
                self.temperature = max(0.05, float(tdata.get("temperature", 1.0 / max(1e-6, self.platt_a))))
                if "calibrated_threshold" in tdata:
                    self.threshold = float(tdata["calibrated_threshold"])
            else:
                self.temperature = max(0.05, float(tdata.get("temperature", 1.0)))
        return True

    def decode_label(self, raw_label: str) -> str:
        """Maps an IL-TUR integer label ID to its IPC section code when available."""
        return self.label_map_ipc.get(str(raw_label), str(raw_label))

    def _try_load(self) -> None:
        try:
            if not self._load_metadata():
                return
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device).eval()
            self.available = True
            self.load_error = None
        except Exception as exc:
            self.available = False
            self.load_error = f"{type(exc).__name__}: {exc}"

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
            raw_logits = self._model(**inputs).logits[0]
            if self.platt_a is not None:
                logits = self.platt_a * raw_logits + self.platt_b
            else:
                logits = raw_logits / float(self.temperature)
            probs = torch.sigmoid(logits).detach().cpu().tolist()
        decoded: Dict[str, float] = {}
        for raw_label, p in zip(self.labels, probs):
            ipc_code = self.decode_label(raw_label)
            prob = float(p)
            if ipc_code not in decoded or prob > decoded[ipc_code]:
                decoded[ipc_code] = prob
        return decoded

    def predict_charges(self, text: str, top_k: int = 4) -> List[Tuple[str, float]]:
        """Returns top predicted (ipc_section, prob) pairs exceeding threshold."""
        probs = self.predict_proba(text)
        if not probs:
            return []
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        selected = [(lbl, p) for lbl, p in ranked if p >= self.threshold][:top_k]
        return selected if selected else ranked[:1]
