import json
import os
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional
from src.core.schema import LegalIngredients, PrecedentCase
from src.stage2_graph.graph_builder import GraphBuilder
from src.stage2_graph.temporal_guard import TemporalGuard

class CaseBaseLegalKG:
    """
    Stage 2 Component: Manages the offline historical precedent knowledge base.
    Crucially, outcomes (verdicts, sentences) are masked offline during retrieval.
    """
    def __init__(self, data_path: Optional[str] = None):
        if data_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            data_path = os.path.join(base_dir, "data", "seed_cases.json")

        self.builder = GraphBuilder()
        self.temporal_guard = TemporalGuard()
        self.raw_cases: List[Dict[str, Any]] = []
        self.case_graphs: Dict[str, nx.DiGraph] = {}
        self.masked_outcomes: Dict[str, Dict[str, Any]] = {}
        self.case_metadata: Dict[str, Dict[str, Any]] = {}

        if os.path.exists(data_path):
            with open(data_path, "r", encoding="utf-8") as f:
                self.raw_cases = json.load(f)

        for case_data in self.raw_cases:
            cid = case_data["case_id"]
            ingredients = LegalIngredients(**case_data["ingredients"])
            G = self.builder.build_query_graph(ingredients, case_id=cid)
            self.case_graphs[cid] = G
            self.masked_outcomes[cid] = case_data["ground_truth"]
            self.case_metadata[cid] = {
                "title": case_data["title"],
                "decision_date": case_data["decision_date"],
                "facts_text": case_data["facts_text"],
                "ingredients": case_data["ingredients"]
            }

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
