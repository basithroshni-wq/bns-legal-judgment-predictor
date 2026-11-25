# BNS-Aware, Statute-Constrained, Explainable Legal Judgment Predictor

M.Tech Project implementing a 4-stage neuro-symbolic pipeline for Indian Criminal Law (supporting both **IPC 1860** and the **Bharatiya Nyaya Sanhita / BNS 2024**).

## System Architecture

1. **FIR Understanding:** Extracts structured legal ingredients (`IngredientExtractor` via open-weight HuggingFace / local Ollama / deterministic fallback), validates against raw text (`FactValidator`), and maps IPC $\leftrightarrow$ BNS canonical nodes (`IPC_BNS_Aligner`).
2. **Graph Construction:** Builds typed incident subgraphs (`GraphBuilder`) and enforces chronological precedent isolation (`TemporalGuard`).
3. **Non-Cosine Graph Similarity Retrieval:** Combines **Personalized PageRank**, **Weisfeiler-Lehman (WL) Graph Kernels**, and **Fused Gromov-Wasserstein Optimal Transport** (`LearnedRankFusion`).
4. **Prediction, Constraints & Explainability:** Graph label propagation, **Neuro-Symbolic Statute Constraint Masker (0% statutory violations)**, **Nearest-Miss Counterfactual Finder**, and **Confidence Gate**.

## Run on Kaggle (Free GPU)

1. Upload `notebooks/bns_legal_predictor_kaggle.ipynb` to Kaggle and set **Accelerator = GPU T4 x2** and **Internet = On**.
2. Cell 2 automatically clones this GitHub repository directly into `/kaggle/working/`:
   ```bash
   git clone --depth 1 https://github.com/basithroshni-wq/bns-legal-judgment-predictor.git
   ```
3. Use Cell 4's interactive PDF/FIR dashboard inside Kaggle or set `LAUNCH_STREAMLIT_TUNNEL = True` in Cell 5 for a live Streamlit web URL.

## Run Locally (CPU / Streamlit)

```bash
pip install -r requirements.txt
streamlit run src/app/streamlit_app.py
```

## Run Automated Tests

```bash
pytest -v tests/
```
