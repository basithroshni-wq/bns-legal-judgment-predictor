import json
import os
from collections import Counter
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional, Union
from src.core.schema import LegalIngredients
from src.stage2_graph.graph_builder import GraphBuilder
from src.stage2_graph.temporal_guard import TemporalGuard


class CaseBaseLegalKG:
    """
    Stage 2 Component: Manages the offline historical precedent knowledge base.
    Supports loading one or multiple JSON corpora (e.g., curated `seed_cases.json`
    plus real Supreme Court judgments from `data/processed/real_case_base_train.json`).
    Crucially, outcomes (verdicts, sentences) are masked offline during retrieval.
    """

    def __init__(
        self,
        data_path: Optional[Union[str, List[str]]] = None,
        extra_paths: Optional[List[str]] = None,
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if data_path is None:
            paths = [os.path.join(base_dir, "data", "seed_cases.json")]
        elif isinstance(data_path, list):
            paths = list(data_path)
        else:
            paths = [data_path]
        if extra_paths:
            paths.extend(extra_paths)

        self.builder = GraphBuilder()
        self.temporal_guard = TemporalGuard()
        self.raw_cases: List[Dict[str, Any]] = []
        self.case_graphs: Dict[str, nx.DiGraph] = {}
        self.masked_outcomes: Dict[str, Dict[str, Any]] = {}
        self.case_metadata: Dict[str, Dict[str, Any]] = {}
        self.source_counts: Dict[str, int] = {}

        seen_ids = set()
        src_counter: Counter = Counter()
        for p in paths:
            if not p or not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                records = json.load(f)
            for case_data in records:
                cid = case_data["case_id"]
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                self.raw_cases.append(case_data)
                ingredients = LegalIngredients(**case_data["ingredients"])
                G = self.builder.build_query_graph(ingredients, case_id=cid)
                self.case_graphs[cid] = G
                self.masked_outcomes[cid] = case_data["ground_truth"]
                src_label = str(case_data.get("source", "illustrative_seed"))
                src_counter[src_label] += 1
                self.case_metadata[cid] = {
                    "title": case_data["title"],
                    "decision_date": case_data["decision_date"],
                    "facts_text": case_data["facts_text"],
                    "ingredients": case_data["ingredients"],
                    "source": src_label,
                }
        self.source_counts = dict(src_counter)

    def get_admissible_precedents(self, query_date: str = "2024-08-01") -> List[Tuple[str, nx.DiGraph, Dict[str, Any]]]:
        """
        Retrieves admissible case graphs filtered by the temporal guard.
        Outcomes remain strictly masked.
        """
        filtered_raw = self.temporal_guard.filter_precedents(self.raw_cases, query_date)
        admissible = []
        for c in filtered_raw:
            cid = c["case_id"]
            admissible.append((cid, self.case_graphs[cid], self.case_metadata[cid]))
        return admissible

    def reveal_outcome(self, case_id: str) -> Dict[str, Any]:
        """Reveals outcome only during final label propagation / nearest-miss analysis."""
        return self.masked_outcomes.get(case_id, {})
