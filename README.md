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
- **Gated (Requires HF Token):** `Exploration-Lab/IL-TUR` (`ILSI`/`ILDC`), `opennyaiorg/InRhetoricalRoles`.
- **Direct Pretrained Weights:** `law-ai/InLegalBERT`, `NamanAnand66/Nyaya-1.5B`, `nsi319/legal-led-base-16384`.
