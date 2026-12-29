# BNS-Aware, Statute-Constrained, Explainable Legal Judgment Predictor

M.Tech Project implementing a 4-stage neuro-symbolic pipeline for Indian Criminal Law (supporting both **IPC 1860** and the **Bharatiya Nyaya Sanhita / BNS 2024**).

## System Architecture

1. **FIR Understanding (Hybrid Fusion):** Combines an externalized Indian legal lexicon ([legal_lexicon.json](data/legal_lexicon.json)) with fuzzy typo matching, negative valid-word guard ([english_guard_words.txt](data/english_guard_words.txt)), irregular-verb lemmatization, and optional open-weight LLM (`Qwen2.5-3B-Instruct` via HuggingFace / local Ollama). In `hybrid` mode, deterministic field-level fusion preserves lexicon precision (`farsa`, `50 lakh`, `mob`, negation) while letting the LLM fill proper-name gender and unseen context. Backed by a two-tier span-grounded `FactValidator` and `IPC_BNS_Aligner` (52 mapped sections).
2. **Graph Construction & Temporal Guard:** Builds typed incident subgraphs (`GraphBuilder`, including `OFFENCE_SIGNAL` nodes and coarse `weapon_category`) over a 30-case masked precedent base (`CaseBaseLegalKG`), enforcing chronological isolation (`TemporalGuard`).
3. **Hybrid Graph + Lexical Retrieval:** Fuses **Personalized PageRank**, **Weisfeiler-Lehman (WL) Graph Kernels**, **Fused Gromov-Wasserstein Optimal Transport**, and sparse **BM25** lexical retrieval (`LearnedRankFusion`) with raw-similarity confidence calibration.
4. **Prediction, Constraints & Explainability:** Similarity-weighted label propagation, **Neuro-Symbolic Statute Constraint Masker (0% statutory violations, strict open-interval bounds, derivative `34/120B/149` inheritance)**, **Nearest-Miss Counterfactual Finder**, and **Confidence Gate**.

## Run Locally (CPU / Streamlit / FastAPI)

```bash
pip install -r requirements.txt
streamlit run src/app/streamlit_app.py
# Or REST API (includes /api/predict and /api/predict-pdf):
uvicorn src.app.api:app --reload
```

## Run Automated Tests & Benchmarks

```bash
pytest -v tests/
python scripts/eval_20_firs.py
python scripts/run_ablations.py
# With open-weight LLM on GPU (Colab / Kaggle):
python scripts/run_ablations.py --with-llm --model-id Qwen/Qwen2.5-3B-Instruct
```

## Run on Kaggle / Google Colab (Free T4 GPU)

Upload `notebooks/bns_legal_predictor_kaggle.ipynb` to Kaggle (**GPU T4 x2**, **Internet = On**) or clone directly in Colab:

```bash
git clone --depth 1 https://github.com/basithroshni-wq/bns-legal-judgment-predictor.git
```

## Verified Phases 1–3 Ablation (Google Colab Tesla T4 GPU, 30-Case Base, 20 Detailed FIRs)

| Configuration | Field Acc | In-Seed Hit | OOD Hit | Unconstrained Viol% | Constrained Viol% | Leaks | Abstain% | Span Ground% | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lexicon_graph_only` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 25.0% | **0.0%** | 0 | 60.0% | **100.0%** | 54.9 |
| `lexicon_hybrid_bm25_graph` | 125/127 (98.4%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | **40.0%** | **100.0%** | 56.4 |
| `llm_only (Nyaya-1.5B)` | 94/127 (74.0%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | 70.0% | 37.0% | 12381.0 |
| `hybrid_fusion (Nyaya-1.5B+Lex)` | **125/127 (98.4%)** | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | **40.0%** | 70.2% | 67.0* |
| `llm_only_1shot (Qwen2.5-3B)` | 104/127 (81.9%) | 12/12 (100.0%) | 8/8 (100.0%) | 15.0% | **0.0%** | 0 | 60.0% | 97.8% | 14696.2 |
| `hybrid_fusion (Qwen2.5-3B+Lex)` | 124/127 (97.6%) | 12/12 (100.0%) | 8/8 (100.0%) | 20.0% | **0.0%** | 0 | **40.0%** | 98.6% | 57.9* |

*\*`hybrid_fusion` reused memoized LLM generations during ablation (`~12.4 s` uncached for Nyaya-1.5B, `~14.75 s` uncached for Qwen2.5-3B on T4 GPU).*

### Verified Open-Source Datasets & Pretrained Weights
- **Ungated (Zero Token):** `Yashaswat/Indian-Legal-Text-ABS` (`IN-Abs`: 3,599/900/100 SC judgments), `navaneeth005/BNS_definitions` (358 sections), `GSMS-B/indian-law-ipc-to-bns-ipc-bns` (569 rows), `ninadn/indian-legal`.
- **Gated (Requires `HF_TOKEN` in Colab Secrets / env):** `Exploration-Lab/IL-TUR` (`lsi` 66.1k rows, `cjpe` 42.5k, `summ` 7.13k, `bail` 354k), `opennyaiorg/InRhetoricalRoles`.
- **Direct Pretrained Weights:** `law-ai/InLegalBERT`, `NamanAnand66/Nyaya-1.5B`, `nsi319/legal-led-base-16384`.

## Verified Phases 4–5 `IN-Abs` Summariser ROUGE Benchmark (25 Real Indian SC Judgments)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Compression% | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LegalSummarizer (extractive, k=6)` | **35.25** | **9.10** | **17.68** | 11.8% | **177.6** |
| `zero-shot nsi319/legal-led-base-16384` | 22.20 | 4.87 | 14.17 | 4.9% | 3419.9 |
| `fine-tuned legal-led-base-16384 (1k IN-Abs, 2ep)` | 24.37 | 6.22 | 15.37 | 5.3% | 2187.8 |

*Fine-tuning `nsi319/legal-led-base-16384` on `1,000` `IN-Abs` judgments (Kaggle GPU T4 x2, `train_loss: 3.1695 → 2.6851`, `val_loss: 2.8315 → 2.7755`) improved every ROUGE metric over zero-shot (`+2.17` R1, `+1.35` R2, `+1.20` RL) and ran `36%` faster. Our zero-hallucination, CPU-only extractive `LegalSummarizer` still wins by **`+10.88` ROUGE-1**, **`+2.88` ROUGE-2**, **`+2.31` ROUGE-L**, and **`12.3×` lower latency**.*

## Verified Phase 4 `law-ai/InLegalBERT` Training (`Exploration-Lab/IL-TUR`, `lsi`, 5,000 train / 5,000 val, 50 labels)

| Epoch | Loss | Tuned Thr | Micro-F1 | Macro-F1 | P@1 | P@3 | P@5 | Hamming Loss |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.9980 | 0.55 | 0.3133 | 0.2154 | 0.421 | 0.292 | 0.250 | 0.1408 |
| 2 | 0.8496 | 0.60 | 0.3586 | 0.2588 | 0.467 | 0.331 | 0.277 | 0.1140 |
| **3 (Best)** | **0.7912** | **0.60** | **0.3713** | **0.2730** | **0.4752** | **0.3414** | **0.2845** | **0.1106** |

Phase 4 also adds **Split Conformal Prediction** (`SplitConformalCalibrator`, 90% target coverage, statute-clipped sets), a **Factor-Flip `"What-If"` Counterfactual Engine** (`POST /api/counterfactuals`), and full `34/34` passing pytest tests.

## Verified Phase 5 Full-Scale `law-ai/InLegalBERT` (`IL-TUR/lsi`: 42,750 train / 10,181 dev / 13,019 untouched test, 100 labels)

| Split / Epoch | Loss | Tuned Thr | Micro-F1 | Macro-F1 | P@1 | P@3 | P@5 | Hamming Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Val Ep 1 | 0.7001 | 0.65 | 0.3706 | 0.1804 | 0.4973 | 0.3581 | 0.3014 | 0.0565 |
| Val Ep 2 | 0.5281 | 0.70 | 0.4021 | 0.2213 | 0.5280 | 0.3937 | 0.3318 | 0.0520 |
| Val Ep 3 | 0.4755 | 0.70 | 0.4145 | 0.2543 | 0.5469 | 0.4076 | 0.3409 | 0.0514 |
| Val Ep 4 | 0.4440 | 0.70 | 0.4180 | 0.2659 | 0.5569 | 0.4160 | 0.3467 | 0.0508 |
| **Val Ep 5 (Best)** | **0.4293** | **0.70** | **0.4199** | **0.2645** | **0.5547** | **0.4173** | **0.3482** | **0.0499** |
| **Untouched `lsi_test` (13,019 rows)** | — | **0.70** | **0.4122** | **0.2648** | **0.5596** | **0.4137** | **0.3446** | **0.0503** |

- **Checkpoint Backup:** Google Drive (`/content/drive/MyDrive/bns_models/inlegalbert_lsi_full`).
- **`IL-TUR → IPC` Label Map:** `scripts/build_ilsi_label_map.py` decoded **`98/100`** statutes (`38` directly verified in the core BNS mapping). Live smoke test: murder FIR → `IPC 304 (91.9%), 302 (91.5%), 300 (83.6%)`; rash driving FIR → `IPC 304A (89.2%), 304 (84.2%), 279 (83.4%), 337 (70.7%)`.
- **Zero-Shot BNS Transfer:** `BNSZeroShotMatcher` indexes all **358** official `navaneeth005/BNS_definitions` provisions via sparse BM25 (CPU-safe, no cosine similarity).
- **Tests:** **`40/40`** passing pytest tests.

### Verified Phase 5 Split Conformal Coverage (`dev=10,181 → test=13,019`, `ECE(10-bin) = 0.3172`)

| Nominal Target | Empirical Coverage | Mean Set Size (of 100) | Abstain Rate (>5) | `q_hat` |
| :---: | :---: | :---: | :---: | :---: |
| 0.50 | **0.6580** | 2.583 | 9.2% | 0.9529 |
| 0.70 | **0.7567** | 4.763 | 40.2% | 0.9617 |
| 0.80 | **0.8238** | 6.881 | 69.2% | 0.9673 |
| **0.90** | **0.9041** | **11.718** | 96.6% | 0.9762 |
| **0.95** | **0.9513** | **18.859** | 100.0% | 0.9838 |

*(Every nominal target level is met or exceeded on untouched `lsi_test`. **Post-hoc 2-parameter Platt scaling (`sigmoid(1.0847·z - 2.2201)`)** cut 10-bin ECE by **90.8%** — from `0.3170` → **`0.0291`** — and tightened mean set sizes across targets: `11.72 → 10.10` @90%, `6.88 → 5.06` @80%, `4.76 → 2.98` @70%, `2.58 → 1.55` @50% (`0%` abstain); see [conformal_before_after_temp.png](results/plots/conformal_before_after_temp.png).)*

## Verified Phase 8 Real-to-Real Scaling Benchmark (`112` Untouched Held-Out Indian SC Criminal Judgments)

Scaled the precedent pool from **`50` curated seeds** to **`501` precedents** (`451` real Indian Supreme Court criminal judgments from ungated `IN-Abs`, `99.3%` real extracted years + `50` curated seeds) with **2-stage coarse-to-fine retrieval (`BM25 + PPR → top-60 → WL + OT`)**:

| Corpus Mode | Pool Size | Any-IPC Hit% | Primary-IPC Hit% | Viol% | Leaks | Abstain% | Verbatim% | Mean Latency (CPU)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `50_curated_seeds` | 50 | 58.0% | 52.7% | **0.0%** | 0 | 62.5% | **100.0%** | 806.8 ms |
| `real_sc_corpus_only` | 451 | 68.8% | **64.3%** | **0.0%** | 0 | **35.7%** | **100.0%** | 1026.3 ms |
| **`real_sc_plus_50_seeds`** | **501** | **69.6%** | **64.3%** | **0.0%** | 0 | 39.3% | **100.0%** | 1073.9 ms |

*\*Includes live Platt-calibrated `InLegalBERT` encoding 512 tokens of long 2,500-char SC judgments on laptop CPU; 9× corpus expansion added only `+220 ms` thanks to 2-stage coarse-to-fine shortlisting.*
- **Tests:** **`46/46`** passing pytest tests. **Plots:** 6 publication-ready 300-DPI PNGs in `results/plots/`.
