import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple
import networkx as nx

try:
    from rank_bm25 import BM25Okapi
    RANK_BM25_AVAILABLE = True
except ImportError:
    RANK_BM25_AVAILABLE = False

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "her", "him", "his", "in", "into", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "them", "they", "this", "to", "upon", "was",
    "were", "who", "with", "over", "near", "after", "before", "under", "during",
}


def tokenize_legal_text(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer with light stopword filtering for BM25."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class BM25Similarity:
    """
    Stage 3 Lexical Safety-Net Component: Sparse probabilistic BM25 retrieval over
    raw precedent `facts_text` (no cosine similarity). Ensures unseen words, idioms,
    and rare statutory cues still match relevant precedents even if Stage 1 misses a field.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def _bm25_fallback(self, query_tokens: List[str], corpus_tokens: List[List[str]]) -> List[float]:
        """Pure-Python BM25Okapi implementation used when `rank-bm25` is not installed."""
        n_docs = len(corpus_tokens)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        doc_lens = [len(d) for d in corpus_tokens]
        avgdl = sum(doc_lens) / max(1, n_docs) or 1.0
        doc_freqs: Counter = Counter()
        for doc in corpus_tokens:
            for tok in set(doc):
                doc_freqs[tok] += 1

        scores: List[float] = []
        for doc, dl in zip(corpus_tokens, doc_lens):
            tf_counts = Counter(doc)
            score = 0.0
            for q in query_tokens:
                df = doc_freqs.get(q, 0)
                if df == 0:
                    continue
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_counts.get(q, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append(score)
        return scores

    def compute_similarity(
        self,
        query_text: str,
        precedent_cases: List[Tuple[str, nx.DiGraph, Dict[str, Any]]],
    ) -> List[Tuple[str, float]]:
        """
        Scores raw FIR text against all admissible precedent `facts_text` records.
        Returns sorted list of (case_id, normalized_similarity_in_0_1).
        """
        if not precedent_cases:
            return []

        candidate_ids = [cid for cid, _, _ in precedent_cases]
        corpus_tokens = [
            tokenize_legal_text(meta.get("facts_text", "") + " " + meta.get("title", ""))
            for _, _, meta in precedent_cases
        ]
        query_tokens = tokenize_legal_text(query_text)

        if not query_tokens or all(len(doc) == 0 for doc in corpus_tokens):
            return [(cid, 0.0) for cid in candidate_ids]

        if RANK_BM25_AVAILABLE:
            bm25 = BM25Okapi(corpus_tokens, k1=self.k1, b=self.b)
            raw_scores = [max(0.0, float(s)) for s in bm25.get_scores(query_tokens)]
        else:
            raw_scores = [max(0.0, float(s)) for s in self._bm25_fallback(query_tokens, corpus_tokens)]

        max_s = max(raw_scores, default=0.0)
        if max_s > 0:
            results = [(cid, s / max_s) for cid, s in zip(candidate_ids, raw_scores)]
        else:
            results = [(cid, 0.0) for cid in candidate_ids]

        results.sort(key=lambda x: x[1], reverse=True)
        return results
