# Ablation Results (7-Row Full Comparison)

| Configuration | Field Acc | In-Seed Hit | OOD Hit | Unconstrained Viol% | Constrained Viol% | Leaks | Abstain% | Span Ground% | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lexicon_graph_only` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 25.0% | **0.0%** | 0 | 60.0% | **100.0%** | 54.9 |
| `lexicon_hybrid_bm25_graph` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | **40.0%** | **100.0%** | 56.4 |
| `llm_only (Nyaya-1.5B)` | 94/127 (74.0%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | 70.0% | 37.0% | 12381.0 |
| `hybrid_fusion (Nyaya-1.5B+Lex)` | **125/127 (98.4%)** | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | **40.0%** | 70.2% | 67.0* |
| `llm_only_1shot (Qwen2.5-3B)` | 104/127 (81.9%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | 60.0% | 97.8% | 14696.2 |
| `hybrid_fusion (Qwen2.5-3B+Lex)` | 124/127 (97.6%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | **40.0%** | 98.6% | 57.9* |
| **`neuro_symbolic_full (InLegalBERT+Graph+BM25+Mask)`** | **125/127 (98.4%)** | **12/12 (100.0%)** | **8/8 (100.0%)** | 35.0% | **0.0%** | 0 | **40.0%** | **100.0%** | **235.8** *(CPU)* |

*\*`hybrid_fusion` reused memoized LLM outputs on T4 GPU (`~12.4 s` / `~14.75 s` uncached). `neuro_symbolic_full` ran live `InLegalBERT` (438 MB, 98 decoded IPC codes) purely on laptop CPU.*
