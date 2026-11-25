import numpy as np
import networkx as nx
from typing import List, Dict, Tuple, Any
from scipy.spatial.distance import cdist

try:
    import ot
    POT_AVAILABLE = True
except ImportError:
    POT_AVAILABLE = False

class OptimalTransportGraphSimilarity:
    """
    Stage 3 Novel Component: Fused Gromov-Wasserstein (FGW) Optimal Transport.
    Calculates the minimal earth-mover transport effort to align the node features
    and intra-graph topological geodesic structures of the query case and precedent cases.
    """
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha  # trade-off between node feature cost (M) and structure cost (C)

    def _extract_graph_matrices(self, G: nx.DiGraph) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extracts node feature matrix X, intra-graph shortest path matrix C, and uniform distribution p."""
        nodes = list(G.nodes())
        n = len(nodes)
        if n == 0:
            return np.zeros((1, 2)), np.zeros((1, 1)), np.array([1.0])

        features = []
        for node in nodes:
            feat = G.nodes[node].get("features", [0.0, 0.0])
            # standardize to length 3
            if len(feat) < 3:
                feat = list(feat) + [0.0] * (3 - len(feat))
            features.append(feat[:3])
        X = np.array(features, dtype=np.float64)

        # Structure matrix C (shortest path matrix normalized)
        try:
            undir = G.to_undirected()
            lengths = dict(nx.all_pairs_shortest_path_length(undir))
            C = np.zeros((n, n), dtype=np.float64)
            for i, u in enumerate(nodes):
                for j, v in enumerate(nodes):
                    C[i, j] = lengths.get(u, {}).get(v, 5.0)
            max_c = np.max(C)
            if max_c > 0:
                C = C / max_c
        except Exception:
            C = np.zeros((n, n), dtype=np.float64)

        p = np.ones(n, dtype=np.float64) / n
        return X, C, p

    def compute_similarity(
        self,
        query_graph: nx.DiGraph,
        precedent_cases: List[Tuple[str, nx.DiGraph, Dict[str, Any]]]
    ) -> List[Tuple[str, float]]:
        """
        Computes FGW Optimal Transport distance and converts it into similarity.
        Returns sorted list of (case_id, similarity_score).
        """
        X_q, C_q, p_q = self._extract_graph_matrices(query_graph)

        results = []
        for cid, prec_graph, _ in precedent_cases:
            X_p, C_p, p_p = self._extract_graph_matrices(prec_graph)

            # Node feature cost matrix M
            M = cdist(X_q, X_p, metric="euclidean")
            max_m = np.max(M)
            if max_m > 0:
                M = M / max_m

            distance = 1.0
            if POT_AVAILABLE:
                try:
                    # Fused Gromov-Wasserstein
                    fgw_dist = ot.gromov.fused_gromov_wasserstein2(
                        M, C_q, C_p, p_q, p_p, loss_fun="square_loss", alpha=self.alpha, numItermax=50
                    )
                    distance = float(fgw_dist)
                except Exception:
                    # Fallback Wasserstein on feature matrix M
                    try:
                        w_dist = ot.emd2(p_q, p_p, M)
                        distance = float(w_dist)
                    except Exception:
                        distance = float(np.mean(M))
            else:
                distance = float(np.mean(M))

            # Convert distance to bounded similarity in [0, 1]
            similarity = float(np.exp(-2.0 * max(0.0, distance)))
            results.append((cid, similarity))

        results.sort(key=lambda x: x[1], reverse=True)
        return results
