import pytest
import networkx as nx
from src.core.schema import LegalIngredients
from src.stage2_graph.graph_builder import GraphBuilder
from src.stage2_graph.case_base_kg import CaseBaseLegalKG
from src.stage3_retrieval.pagerank_similarity import PersonalizedPageRankSimilarity
from src.stage3_retrieval.wl_kernel import WeisfeilerLehmanGraphKernel
from src.stage3_retrieval.optimal_transport import OptimalTransportGraphSimilarity
from src.stage3_retrieval.rank_fusion import LearnedRankFusion

def test_non_cosine_retrieval_components():
    kg = CaseBaseLegalKG()
    precedents = kg.get_admissible_precedents("2024-08-01")
    assert len(precedents) > 0

    builder = GraphBuilder()
    q_ing = LegalIngredients(
        weapon_type="sharp_axe",
        injury_severity="fatal_brain_damage",
        death_caused=True,
        intent_premeditated=True,
        num_accused=3
    )
    q_graph = builder.build_query_graph(q_ing)

    # 1. Test Personalized PageRank
    ppr = PersonalizedPageRankSimilarity()
    s_ppr = ppr.compute_similarity(q_ing.model_dump(), precedents)
    assert len(s_ppr) == len(precedents)
    assert 0.0 <= s_ppr[0][1] <= 1.0

    # 2. Test Weisfeiler-Lehman Graph Kernel
    wl = WeisfeilerLehmanGraphKernel(iterations=2)
    s_wl = wl.compute_similarity(q_graph, precedents)
    assert len(s_wl) == len(precedents)
    assert 0.0 <= s_wl[0][1] <= 1.0

    # 3. Test Optimal Transport
    ot = OptimalTransportGraphSimilarity(alpha=0.5)
    s_ot = ot.compute_similarity(q_graph, precedents)
    assert len(s_ot) == len(precedents)
    assert 0.0 <= s_ot[0][1] <= 1.0

    # 4. Test Rank Fusion
    fusion = LearnedRankFusion()
    fused = fusion.fuse_rankings(s_ppr, s_wl, s_ot, top_k=3)
    assert len(fused) == 3
    # Axe murder case CASE_2017_SC_101 should be ranked #1
    assert fused[0][0] == "CASE_2017_SC_101"
