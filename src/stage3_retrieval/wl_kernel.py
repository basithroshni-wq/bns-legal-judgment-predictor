import hashlib
import networkx as nx
from typing import List, Dict, Tuple, Any
from collections import Counter

class WeisfeilerLehmanGraphKernel:
    """
    Stage 3 Novel Component: Weisfeiler-Lehman (WL) subtree graph kernel.
    Measures topological subgraph structure equivalence between the query case graph
    and historical precedent graphs without relying on surface text cosine similarity.
    """
    def __init__(self, iterations: int = 2):
        self.iterations = iterations

    def _get_node_label(self, G: nx.Graph, node: str) -> str:
        attrs = G.nodes[node]
        node_type = attrs.get("type", "Generic")
        label = attrs.get("label", node)
        return f"{node_type}:{label}"

    def _compute_wl_features(self, G: nx.Graph) -> Counter:
        """Runs the 1-dim Weisfeiler-Lehman relabeling for H iterations."""
        current_labels = {node: self._get_node_label(G, node) for node in G.nodes()}
        feature_counts = Counter(current_labels.values())

        for _ in range(self.iterations):
            new_labels = {}
            for node in G.nodes():
                # multiset of neighbors
                neighbors = sorted([current_labels[nbr] for nbr in G.neighbors(node)])
                signature = f"{current_labels[node]}_" + "_".join(neighbors)
                # compress with md5 hash
                compressed = hashlib.md5(signature.encode("utf-8")).hexdigest()[:8]
                new_labels[node] = compressed
            current_labels = new_labels
            feature_counts.update(current_labels.values())

        return feature_counts

    def compute_similarity(
        self,
        query_graph: nx.DiGraph,
        precedent_cases: List[Tuple[str, nx.DiGraph, Dict[str, Any]]]
    ) -> List[Tuple[str, float]]:
        """
        Computes normalized WL graph kernel similarity between query graph and all precedent graphs.
        Returns sorted list of (case_id, similarity_score).
        """
        query_counts = self._compute_wl_features(query_graph.to_undirected())
        query_norm = sum(v ** 2 for v in query_counts.values()) ** 0.5

        results = []
        for cid, prec_graph, _ in precedent_cases:
            prec_counts = self._compute_wl_features(prec_graph.to_undirected())
            prec_norm = sum(v ** 2 for v in prec_counts.values()) ** 0.5

            if query_norm == 0 or prec_norm == 0:
                score = 0.0
            else:
                dot_product = sum(query_counts[k] * prec_counts.get(k, 0) for k in query_counts)
                score = dot_product / (query_norm * prec_norm)

            results.append((cid, float(score)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results
