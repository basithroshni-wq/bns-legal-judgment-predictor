# Ablation Results (Google Colab Tesla T4 GPU, 30-Case Precedent Base, 20 Detailed FIRs)

| Configuration | Field Acc | In-Seed Hit | OOD Hit | Unconstrained Viol% | Constrained Viol% | Leaks | Abstain% | Span Ground% | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lexicon_graph_only` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 25.0% | **0.0%** | 0 | 60.0% | 100.0% | 54.9 |
| `lexicon_hybrid_bm25_graph` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | 40.0% | 100.0% | 56.4 |
| `llm_only_1shot (Qwen2.5-3B)` | 104/127 (81.9%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | 60.0% | 97.8% | 14696.2 |
| `hybrid_fusion (Qwen2.5-3B+Lex)` | 124/127 (97.6%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | 40.0% | 98.6% | 57.9* |

*\*`hybrid_fusion` reused memoized `llm_only_1shot` generations during ablation (`~14.75 s` uncached end-to-end on T4 GPU).*
