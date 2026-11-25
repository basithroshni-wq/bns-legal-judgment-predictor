import networkx as nx
from typing import List, Dict, Tuple, Any

class PersonalizedPageRankSimilarity:
    """
    Stage 3 Novel Component: Random-walk with restart starting from the query case's
    extracted facts over the case-ingredient bipartite legal knowledge graph.
    """
    def __init__(self, alpha: float = 0.85):
        self.alpha = alpha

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

        # Extract query fact tokens
        query_fact_nodes = [
            f"weapon:{query_ingredients.get('weapon_type', 'none')}",
            f"injury:{query_ingredients.get('injury_severity', 'none')}",
            f"death:{query_ingredients.get('death_caused', False)}",
            f"intent:{query_ingredients.get('intent_premeditated', False)}"
        ]
        for qf in query_fact_nodes:
            B.add_node(qf, node_type="Fact")

        # Add precedent cases and their connections to fact nodes
        candidate_case_ids = []
        for cid, _, meta in precedent_cases:
            candidate_case_ids.append(cid)
            B.add_node(cid, node_type="Case")
            ing = meta.get("ingredients", {})
            case_facts = [
                f"weapon:{ing.get('weapon_type', 'none')}",
                f"injury:{ing.get('injury_severity', 'none')}",
                f"death:{ing.get('death_caused', False)}",
                f"intent:{ing.get('intent_premeditated', False)}"
            ]
            for cf in case_facts:
                B.add_node(cf, node_type="Fact")
                B.add_edge(cid, cf, weight=1.0)

        # Build personalization vector seeded on query facts
        personalization = {}
        for node in B.nodes():
            if node in query_fact_nodes:
                personalization[node] = 1.0 / len(query_fact_nodes)
            else:
                personalization[node] = 0.0

        if len(B) == 0:
            return [(cid, 0.0) for cid in candidate_case_ids]

        try:
            ppr_scores = nx.pagerank(B, alpha=self.alpha, personalization=personalization, max_iter=100)
        except Exception:
            # Fallback uniform
            return [(cid, 1.0 / max(1, len(candidate_case_ids))) for cid in candidate_case_ids]

        # Extract only case scores and normalize
        case_scores = []
        for cid in candidate_case_ids:
            score = ppr_scores.get(cid, 0.0)
            case_scores.append((cid, float(score)))

        max_s = max([s for _, s in case_scores], default=1.0)
        if max_s > 0:
            case_scores = [(cid, s / max_s) for cid, s in case_scores]

        case_scores.sort(key=lambda x: x[1], reverse=True)
        return case_scores
