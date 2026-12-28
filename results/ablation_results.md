# Ablation Results — Phases 1–3 (Google Colab Tesla T4 GPU, 30-Case Base, 20 Detailed FIRs)

| Configuration | Field Acc | In-Seed Hit | OOD Hit | Unconstrained Viol% | Constrained Viol% | Leaks | Abstain% | Span Ground% | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lexicon_graph_only` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 25.0% | **0.0%** | 0 | 60.0% | **100.0%** | 54.9 |
| `lexicon_hybrid_bm25_graph` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | **40.0%** | **100.0%** | 56.4 |
| `llm_only (Nyaya-1.5B)` | 94/127 (74.0%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | 70.0% | 37.0% | 12381.0 |
| `hybrid_fusion (Nyaya-1.5B+Lex)` | **125/127 (98.4%)** | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | **40.0%** | 70.2% | 67.0* |
| `llm_only_1shot (Qwen2.5-3B)` | 104/127 (81.9%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | 60.0% | 97.8% | 14696.2 |
| `hybrid_fusion (Qwen2.5-3B+Lex)` | 124/127 (97.6%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | **40.0%** | 98.6% | 57.9* |

*\*`hybrid_fusion` runs reused memoized LLM generations during ablation (`~12.4 s` uncached for Nyaya-1.5B, `~14.75 s` uncached for Qwen2.5-3B on T4 GPU).*

## Phase 3 Summariser Evaluation (20 Detailed FIRs)
- **Verbatim Sentence Grounding:** **49/49 (100.0%)**
- **Structured Fact Retention:** **100.0%**
- **Mean End-to-End Latency:** `46.7 ms` (Windows CPU) / `88.8 ms` (Colab Linux)

## Phase 3 `law-ai/InLegalBERT` Smoke Training (Ungated `IN-Abs` Criminal IPC Subset)
- **Dataset:** `train=90, dev=70, num_labels=28` (derived from first 1,200 rows of `Yashaswat/Indian-Legal-Text-ABS`)
- **Epoch 1:** `loss=0.7003 | micro-F1=0.0901 | macro-F1=0.0714`
- **Epoch 2:** `loss=0.5971 | micro-F1=0.1119 | macro-F1=0.0695`
- **Epoch 3:** `loss=0.5135 | micro-F1=0.1588 | macro-F1=0.0459` (saved checkpoint -> `models/inlegalbert_charges/`)
