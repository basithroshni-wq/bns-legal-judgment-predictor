import networkx as nx
from typing import List, Dict, Tuple, Any


def _property_band(val: float) -> str:
    if val <= 0:
        return "none"
    if val < 50000:
        return "low"
    if val < 500000:
        return "mid"
    return "high"


def _group_band(num_accused: int) -> str:
    if num_accused >= 5:
        return "gang"
    if num_accused >= 2:
        return "group"
    return "solo"


class PersonalizedPageRankSimilarity:
    """
    Stage 3 Novel Component: Random-walk with restart starting from the query case's
    extracted facts over the case-ingredient bipartite legal knowledge graph.
    Includes coarse weapon categories, property/group bands, victim gender, and offence tags
    so unseen phrasing and non-violent offences still connect structurally to precedents.
    """
    def __init__(self, alpha: float = 0.85):
        self.alpha = alpha

    @staticmethod
    def _extract_fact_nodes(ing: Dict[str, Any]) -> List[Tuple[str, float]]:
        nodes: List[Tuple[str, float]] = [
            (f"weapon:{ing.get('weapon_type', 'none')}", 1.2),
            (f"weapon_cat:{ing.get('weapon_category', 'none')}", 0.9),
            (f"injury:{ing.get('injury_severity', 'none')}", 1.2),
            (f"death:{ing.get('death_caused', False)}", 1.5),
            (f"intent:{ing.get('intent_premeditated', False)}", 1.0),
            (f"prop:{_property_band(float(ing.get('property_value') or 0.0))}", 0.7),
            (f"group:{_group_band(int(ing.get('num_accused') or 1))}", 0.6),
        ]
        gender = ing.get("victim_gender", "unknown")
        if gender in {"male", "female"}:
            nodes.append((f"gender:{gender}", 0.5))
        for tag in ing.get("offence_tags") or []:
            nodes.append((f"tag:{tag}", 1.3))
        return nodes

    def compute_similarity(
        self,
        query_ingredients: Dict[str, Any],
        precedent_cases: List[Tuple[str, nx.DiGraph, Dict[str, Any]]]
    ) -> List[Tuple[str, float]]:
        """
        Runs Personalized PageRank seeded at query fact nodes.
        Returns sorted list of (case_id, similarity_score).
        """
        B = nx.Graph()

        query_weighted = self._extract_fact_nodes(query_ingredients)
        total_q_w = sum(w for _, w in query_weighted) or 1.0
        query_fact_nodes = {}
        for qf, w in query_weighted:
            B.add_node(qf, node_type="Fact")
            query_fact_nodes[qf] = w

        # Add precedent cases and their connections to fact nodes
        candidate_case_ids = []
        for cid, _, meta in precedent_cases:
            candidate_case_ids.append(cid)
            B.add_node(cid, node_type="Case")
            ing = meta.get("ingredients", {})
            for cf, w in self._extract_fact_nodes(ing):
                B.add_node(cf, node_type="Fact")
                B.add_edge(cid, cf, weight=w)

        # Build personalization vector seeded on query facts
        personalization = {
            node: (query_fact_nodes[node] / total_q_w if node in query_fact_nodes else 0.0)
            for node in B.nodes()
        }

        if len(B) == 0:
            return [(cid, 0.0) for cid in candidate_case_ids]

        try:
            ppr_scores = nx.pagerank(B, alpha=self.alpha, personalization=personalization, max_iter=100)
        except Exception:
            return [(cid, 1.0 / max(1, len(candidate_case_ids))) for cid in candidate_case_ids]

        case_scores = [(cid, float(ppr_scores.get(cid, 0.0))) for cid in candidate_case_ids]
        max_s = max([s for _, s in case_scores], default=1.0)
        if max_s > 0:
            case_scores = [(cid, s / max_s) for cid, s in case_scores]

        case_scores.sort(key=lambda x: x[1], reverse=True)
        return case_scores
