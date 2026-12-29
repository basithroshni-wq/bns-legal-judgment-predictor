import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from src.stage3_retrieval.bm25_similarity import tokenize_legal_text

try:
    from rank_bm25 import BM25Okapi
    RANK_BM25_AVAILABLE = True
except ImportError:
    RANK_BM25_AVAILABLE = False


_SECTION_NUM_RE = re.compile(r"\b(\d+(?:\(\d+\))?[A-Z]?)\b")

_STATUTORY_BOILERPLATE = {
    "damage", "causing", "caused", "cause", "causes", "shall", "punished", "punishment",
    "imprisonment", "liable", "fine", "term", "years", "year", "either", "description",
    "extend", "less", "whoever", "person", "persons", "act", "acts", "any", "part", "parts",
    "body", "such", "under", "section", "sub", "case", "cases", "means", "said", "time",
    "may", "also", "not", "been", "being", "done", "field", "near", "immediate", "upon",
    "life", "victim", "age", "certain", "saved",
}


def _filter_legal_tokens(text: str) -> List[str]:
    return [t for t in tokenize_legal_text(text) if t not in _STATUTORY_BOILERPLATE]


def _pick_first_str(record: Dict[str, Any], keys: List[str]) -> str:
    for k in keys:
        val = record.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


class BNSZeroShotMatcher:
    """
    Zero-shot Bharatiya Nyaya Sanhita (BNS 2023/2024) provision matcher.

    Scores incoming FIR/case text directly against all 358 official BNS section
    definitions (`data/processed/bns_definitions.json`, downloaded from
    `navaneeth005/BNS_definitions`). Falls back cleanly to the 52 mapped BNS
    titles in `data/ipc_bns_mapping.json` when the full HF file is absent.

    Modes:
      - `bm25` (default): Sparse probabilistic BM25 scoring (zero cosine, zero GPU, <10 ms).
      - `embedding` (optional ablation): `law-ai/InLegalBERT` CLS-representation similarity
        (requires torch/transformers and downloads/loads encoder on demand).
    """

    def __init__(
        self,
        definitions_path: Optional[str] = None,
        mapping_path: Optional[str] = None,
        mode: str = "bm25",
        encoder_name: str = "law-ai/InLegalBERT",
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.definitions_path = definitions_path or os.path.join(base_dir, "data", "processed", "bns_definitions.json")
        self.mapping_path = mapping_path or os.path.join(base_dir, "data", "ipc_bns_mapping.json")
        self.mode = mode
        self.encoder_name = encoder_name

        self.entries: List[Dict[str, str]] = []
        self.source: str = "none"
        self._corpus_tokens: List[List[str]] = []
        self._bm25 = None
        self._encoder = None
        self._tokenizer = None
        self._entry_embeddings = None
        self._bns_to_ipc: Dict[str, str] = {}

        self._load_catalog()

    def _load_mapping_lookup(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.mapping_path):
            return []
        with open(self.mapping_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        for r in rows:
            bns_code = str(r.get("bns", "")).strip()
            ipc_code = str(r.get("ipc", "")).strip()
            if bns_code and ipc_code:
                self._bns_to_ipc[bns_code] = ipc_code
                base_num = bns_code.split("(")[0]
                self._bns_to_ipc.setdefault(base_num, ipc_code)
        return rows

    def _normalize_def_record(self, rec: Dict[str, Any], idx: int) -> Optional[Dict[str, str]]:
        sec_raw = _pick_first_str(
            rec, ["bns_section", "section", "section_number", "sec", "bns", "Section", "BNS_Section", "id"]
        )
        title = _pick_first_str(
            rec, ["title", "section_title", "heading", "name", "offence", "Title", "Section_Title", "chapter_title"]
        )
        definition = _pick_first_str(
            rec,
            [
                "definition",
                "description",
                "text",
                "content",
                "bns_definition",
                "provision",
                "punishment",
                "Definition",
                "Legal Definition",
                "legal_definition",
                "Description",
                "Text",
            ],
        )
        # Fallback: join remaining string fields
        if not definition:
            other_parts = [
                str(v).strip()
                for k, v in rec.items()
                if isinstance(v, str) and v.strip() and str(v).strip() not in (sec_raw, title)
            ]
            definition = " ".join(other_parts)

        if not (title or definition):
            return None

        m = _SECTION_NUM_RE.search(sec_raw)
        sec_clean = m.group(1) if m else (sec_raw or str(idx + 1))
        full_text = f"{title}. {definition}".strip() if title else definition
        base_num = sec_clean.split("(")[0]
        ipc_eq = self._bns_to_ipc.get(sec_clean) or self._bns_to_ipc.get(base_num, "")
        return {
            "bns_section": sec_clean,
            "title": title or f"BNS Section {sec_clean}",
            "definition": definition,
            "full_text": full_text,
            "ipc_equivalent": ipc_eq,
        }

    def _load_catalog(self) -> None:
        mapping_rows = self._load_mapping_lookup()

        loaded: List[Dict[str, str]] = []
        if os.path.exists(self.definitions_path):
            try:
                with open(self.definitions_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list):
                    for idx, rec in enumerate(raw):
                        if isinstance(rec, dict):
                            norm = self._normalize_def_record(rec, idx)
                            if norm:
                                loaded.append(norm)
                if loaded:
                    self.source = "bns_definitions_hf"
            except Exception:
                loaded = []

        if not loaded and mapping_rows:
            for r in mapping_rows:
                bns = str(r.get("bns", "")).strip()
                title = str(r.get("title", "")).strip()
                cat = str(r.get("category", "")).strip()
                if not bns or not title:
                    continue
                desc = f"{title}. Category: {cat}. Court: {r.get('court_tier', '')}."
                if r.get("community_service"):
                    desc += " Community service eligible."
                loaded.append(
                    {
                        "bns_section": bns,
                        "title": title,
                        "definition": desc,
                        "full_text": f"{title}. {desc}",
                        "ipc_equivalent": str(r.get("ipc", "")).strip(),
                    }
                )
            self.source = "ipc_bns_mapping_fallback"

        self.entries = loaded
        self._corpus_tokens = [
            _filter_legal_tokens(f"{e['title']} {e['title']} {e['title']} {e['definition']}")
            for e in self.entries
        ]
        if RANK_BM25_AVAILABLE and len(self._corpus_tokens) >= 10:
            self._bm25 = BM25Okapi(self._corpus_tokens, k1=1.5, b=0.75)

    def _bm25_fallback(self, query_tokens: List[str]) -> List[float]:
        n_docs = len(self._corpus_tokens)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs
        doc_lens = [len(d) for d in self._corpus_tokens]
        avgdl = sum(doc_lens) / max(1, n_docs) or 1.0
        doc_freqs: Counter = Counter()
        for doc in self._corpus_tokens:
            for tok in set(doc):
                doc_freqs[tok] += 1
        scores: List[float] = []
        k1, b = 1.5, 0.75
        for doc, dl in zip(self._corpus_tokens, doc_lens):
            tf_counts = Counter(doc)
            s = 0.0
            for q in query_tokens:
                df = doc_freqs.get(q, 0)
                if df == 0:
                    continue
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_counts.get(q, 0)
                if tf == 0:
                    continue
                s += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl))))
            scores.append(s)
        return scores

    def _score_embedding(self, query_text: str) -> Optional[List[float]]:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if self._encoder is None:
                self._tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
                self._encoder = AutoModel.from_pretrained(self.encoder_name).to(device).eval()

            def encode_batch(texts: List[str]):
                vecs = []
                with torch.no_grad():
                    for i in range(0, len(texts), 32):
                        enc = self._tokenizer(
                            [t[:1000] for t in texts[i : i + 32]],
                            padding=True,
                            truncation=True,
                            max_length=256,
                            return_tensors="pt",
                        ).to(device)
                        out = self._encoder(**enc).last_hidden_state[:, 0, :]
                        out = torch.nn.functional.normalize(out, p=2, dim=-1)
                        vecs.append(out.cpu())
                return torch.cat(vecs, dim=0)

            if self._entry_embeddings is None:
                self._entry_embeddings = encode_batch([e["full_text"] for e in self.entries])
            q_vec = encode_batch([query_text])
            sims = (self._entry_embeddings @ q_vec.T).squeeze(-1).tolist()
            return [max(0.0, float(x)) for x in sims]
        except Exception:
            return None

    def match(self, query_text: str, top_k: int = 3, mode: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns top-k zero-shot BNS provision matches with scores and definition snippets."""
        if not self.entries or not (query_text or "").strip():
            return []

        active_mode = mode or self.mode
        raw_scores: Optional[List[float]] = None
        used_mode = active_mode

        if active_mode == "embedding":
            raw_scores = self._score_embedding(query_text)
            if raw_scores is None:
                used_mode = "bm25_fallback"

        if raw_scores is None:
            q_tokens = _filter_legal_tokens(query_text)
            if not q_tokens:
                return []
            if self._bm25 is not None:
                raw_scores = [max(0.0, float(s)) for s in self._bm25.get_scores(q_tokens)]
            else:
                raw_scores = [max(0.0, float(s)) for s in self._bm25_fallback(q_tokens)]
            used_mode = "bm25" if active_mode == "bm25" else used_mode

        max_s = max(raw_scores, default=0.0)
        if max_s <= 0.0:
            return []

        ranked_idx = sorted(range(len(self.entries)), key=lambda i: raw_scores[i], reverse=True)[:top_k]
        results: List[Dict[str, Any]] = []
        for idx in ranked_idx:
            if raw_scores[idx] <= 0.0:
                continue
            e = self.entries[idx]
            snippet = e["definition"].replace("\n", " ").strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            results.append(
                {
                    "bns_section": e["bns_section"],
                    "title": e["title"],
                    "score": round(raw_scores[idx] / max_s, 3),
                    "raw_score": round(raw_scores[idx], 3),
                    "ipc_equivalent": e["ipc_equivalent"],
                    "snippet": snippet,
                    "source": self.source,
                    "mode": used_mode,
                }
            )
        return results
