# BNS-Aware, Statute-Constrained Legal Judgment Predictor — Complete Project Guide

**M.Tech Project | Indian Criminal Law (IPC 1860 ↔ BNS 2024)**

A local-first, 4-stage neuro-symbolic **decision-support system** that reads a raw police FIR/chargesheet (typed text, PDF, DOCX, or TXT), finds similar past court cases using non-cosine graph retrieval, combines precedent voting with a fine-tuned **Platt-calibrated `InLegalBERT`** model, **guarantees 0% illegal punishments** against the IPC/BNS lawbook, and explains *why* it made every recommendation — with **100% verbatim summaries** and **zero cloud APIs**.

> **Disclaimer:** Academic, educational, and legal research decision-support tool only. Does not constitute formal legal counsel or replace judicial discretion.

---

## 1. Architecture Diagram

```mermaid
flowchart TD
    IN["1. Input Case\n(Text, PDF, DOCX, or TXT)"] --> STRIP["Verdict Stripper\n(Removes JUDGMENT & ORDER\nto prevent outcome leakage)"]
    STRIP --> S1["Stage 1: Hybrid Fact Extractor\n(Legal lexicon + typo matcher +\noptional LLM) & Quote Verifier"]
    S1 --> S2["Stage 2: Typed Case Graph\n& Temporal Guard\n(Blocks future cases)"]

    DB["501 Precedents\n(451 real Indian SC criminal cases\n+ 50 curated landmark scenarios)"] --> S2

    S2 --> S3A["Stage 3a: Fast Shortlist\n(BM25 + Personalized PageRank\npicks top 60 candidates)"]
    S3A --> S3B["Stage 3b: Deep Structure Match\n(WL Graph Kernel + Optimal Transport\nno cosine similarity)"]

    S3B --> LP["Stage 4a: Precedent Voting\n(IPC charges & sentence buckets\nfrom closest past cases)"]
    STRIP --> BERT["Stage 4b: Fine-Tuned InLegalBERT\n(42,750 real IL-TUR cases, 98 IPC codes,\nPlatt-calibrated ECE = 0.0291)"]

    LP --> GUARD["Neuro-Symbolic Fact Guards\n(No murder if nobody died;\nno accidental driving escalation)"]
    BERT --> GUARD

    GUARD --> MASK["Statute Constraint Masker\n(57 IPC-to-BNS lawbook rules\n0% illegal punishments)"]

    MASK --> OUT1["Charges & Penalty\n(IPC + BNS 2024 + Bail + Court Tier\n+ Conformal Prediction Set)"]
    MASK --> OUT2["Explainability\n(Nearest-Miss Case Diff\n+ What-If Factor Flips)"]
    STRIP --> OUT3["Zero-Hallucination Summary\n(100% verbatim key sentences,\n35.25 ROUGE-1)"]
    STRIP --> OUT4["Zero-Shot BNS 2024 Matcher\n(All 358 official BNS definitions,\nfinds new laws like BNS 111)"]
```

---

## 2. How the Project Works (In Plain English)

1. **Anti-Cheating Input Filter:** Accepts raw text, **PDF**, **DOCX**, or **TXT**. If the file contains a court verdict (`JUDGMENT & ORDER`, sentencing lines), the **Verdict Stripper** cuts it off so the AI cannot peek at the answer.
2. **Stage 1 — Fact Extraction:** Pulls structured crime facts (`death_caused`, `weapon_type`, `weapon_category`, `intent_premeditated`, `num_accused`, `victim_age`, `victim_gender`, `property_value`, `intoxicated`, `offence_tags`). Handles transliterated Indian terms (*farsa*, *lathi*, *desi katta*, *tezaab*, *chhaku*, *lakhs*, *crore*), spelling typos (*pistal*, *hemorage*), and negation traps (*"nobody died"*, *"victim survived"*, *"no weapon"*). Every extracted fact is verified against a **verbatim source quote** in the FIR.
3. **Stage 2 — Typed Case Graph & Temporal Guard:** Builds a directed graph connecting *Weapon → Injury → Victim → Intent → Accused → Offence Signals*. The **Temporal Guard** blocks any past case decided *on or after* the query date (**0 temporal leaks**).
4. **Stage 3 — 2-Stage Non-Cosine Precedent Retrieval (`501` Cases):**
   - **Coarse shortlist:** `BM25` + `Personalized PageRank` narrows **501 cases** (`451` real Indian Supreme Court criminal judgments + `50` curated cases) down to the **top 60**.
   - **Fine structural match:** `Weisfeiler-Lehman Graph Kernel` + `Fused Gromov-Wasserstein Optimal Transport` compare crime *roles and structure* — avoiding cosine similarity's blind spot between *"planned ambush"* and *"sudden fight"*.
5. **Stage 4 — Hybrid Prediction, Lawbook Safety & Explainability:**
   - Combines **similarity-weighted precedent voting** with **fine-tuned `InLegalBERT`** (trained on `42,750` `IL-TUR/lsi` judgments, `98/100` IPC codes decoded, **Platt-calibrated** `a=1.0847, b=-2.2201` cutting 10-bin **ECE from `0.3170 → 0.0291`**).
   - **Fact-Consistency Guards** prevent fatal charges when `death_caused=False` and block accidental rash driving (`304A`, Magistrate) from escalating to homicide (`302/304`, Sessions).
   - **Statute Constraint Masker** enforces exact min/max bounds across **57 core IPC ↔ BNS 2024 sections**, crushing illegal punishments from **30–36% down to `0.0%`**.
   - **Extra Trust Layers:**
     - **Split Conformal Prediction Sets** (verified `≥90%` coverage on `13,019` real `IL-TUR` test cases) + automatic **Abstention** (*Needs Human Review*).
     - **Nearest-Miss Counterfactual** (closest case with a different outcome + exact fact diff) & **What-If Factor Flips**.
     - **Extractive `LegalSummarizer`** (100% verbatim sentences, **35.25 ROUGE-1**, beating fine-tuned `Legal-LED` `24.37` at `12.3×` faster speed).
     - **Zero-Shot BNS 2024 Matcher** over all **358** official `navaneeth005/BNS_definitions` provisions (finds unseen laws like **BNS 111 Organised Crime**).

---

## 3. Verified Headline Results (Phases 1–8)

| Benchmark | Key Verified Results |
| :--- | :--- |
| **Automated Test Suite** | **`46/46`** pytest passing *(with live Platt-calibrated `InLegalBERT` on CPU)* |
| **700 Messy FIRs** *(template-perturbed, live `InLegalBERT`)* | Field **`1,050/1,050 (100%)`**, Charge Hit **`700/700 (100%)`**, Unc. Viol **`36.1% → 0.0%`**, Leaks **`0`**, Verdict Strip **`74/74`**, BNS ZS Top-3 **`74.7%`**, Latency **`239.3 ms`** |
| **50 Adversarial FIRs** *(50-case pool, live `InLegalBERT`)* | Field **`212/215 (98.6%)`**, Charge Hit **`50/50 (100%)`**, Viol **`30.0% → 0.0%`**, Abstain **`48.0%`**, BNS ZS Top-3 **`83.3%`**, Verbatim **`97/97 (100%)`** |
| **112 Held-Out Real Indian SC Judgments** *(`IN-Abs` scaling)* | `50` seeds → `501` (`451` real SC + `50` seeds): **Any-IPC `58.0% → 69.6%`**, **Primary-IPC `52.7% → 64.3%`**, **Abstain `62.5% → 35.7%` (real pool)**, **Viol `0.0%`**, **Leaks `0`**, **Verbatim `100.0%`** |
| **13,019 Untouched `IL-TUR/lsi` Test** *(`InLegalBERT`, 100 IPC)* | **`P@1 = 56.0%`**, **`micro-F1 = 41.3%`**, **`macro-F1 = 26.9%`**, **`hamming = 0.0523`** |
| **Split Conformal + Platt Calibration** *(`dev→test`, `n=13,019`)* | **10-bin ECE `0.3170 → 0.0291` (−90.8%)**; `@0.90` cov **`0.9049`** (set size `11.72 → 10.10/100`), `@0.80` **`5.06`**, `@0.70` **`2.98`** |
| **25 Real SC Judgments Summariser ROUGE** *(`IN-Abs`)* | Extractive **`35.25 R1 / 9.10 R2 / 17.68 RL (177.6 ms)`** vs zero-shot `Legal-LED` `22.20` vs fine-tuned `Legal-LED` `24.37 (2187.8 ms)` |

All 6 publication-ready 300-DPI charts live in `results/plots/`, and LaTeX tables live in `results/thesis_tables.tex`.

---

## 4. How to Run

### A. Run Locally (Windows / macOS / Linux — CPU Only, No GPU Required)

```bash
# 1. Clone repo & set up virtual environment
git clone https://github.com/basithroshni-wq/bns-legal-judgment-predictor.git
cd bns-legal-judgment-predictor
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Optional (recommended): enable live InLegalBERT on CPU
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.49.0 httpx
# Place your 10 files from Google Drive (MyDrive/bns_models/inlegalbert_lsi_full)
# into:  models/inlegalbert_charges/

# 4. Fetch ungated datasets (zero HF_TOKEN needed!)
python scripts/fetch_bns_definitions.py        # 358 official BNS 2024 definitions
python scripts/build_real_case_base.py         # 451 real SC train + 112 held-out eval cases

# 5. Launch the interactive Streamlit web UI (http://localhost:8501)
streamlit run src/app/streamlit_app.py

# Or launch the FastAPI REST backend (http://localhost:8000/docs)
uvicorn src.app.api:app --reload
```

**Run Tests & Benchmarks Locally:**
```bash
pytest -v tests/
python scripts/eval_50_firs.py
python scripts/eval_700_messy_firs.py
python scripts/eval_real_vs_seed.py --max-eval 112
python scripts/generate_thesis_plots.py
python scripts/export_thesis_tables.py
```

---

### B. Run in **Kaggle** *(Recommended Cloud Option: 30 hrs/wk Free GPU T4 x2)*

1. Open Kaggle → **Create → New Notebook → File → Import Notebook** → upload `notebooks/bns_legal_predictor_colab.ipynb`.
2. Right sidebar settings:
   - **Accelerator:** `GPU T4 x2` *(or `None` for CPU)*
   - **Internet:** **`ON`**
   - **Input → Add Input → Your Work → Datasets:** attach **`inlegalbert-lsi-full`**
3. Click **Run All**.
   - Cell 2 auto-loads `InLegalBERT` from `/kaggle/input/...` and writes Platt calibration `temperature.json` (`ECE = 0.0291`).
   - Cell 8 (`LAUNCH_STREAMLIT = True` by default) starts Streamlit and prints a public **`https://xxxx.trycloudflare.com`** live demo link!

---

### C. Run in **Google Colab**

1. Open [colab.research.google.com](https://colab.research.google.com) → **Upload** `notebooks/bns_legal_predictor_colab.ipynb`.
2. **Runtime → Change runtime type → `T4 GPU`** *(or `CPU` if free GPU quota is exhausted)*.
3. Click **Run All**.
   - Cell 2 mounts your Google Drive and auto-loads `MyDrive/bns_models/inlegalbert_lsi_full` + applies Platt calibration `temperature.json`.
   - Cell 8 launches the live Streamlit app via a public **`https://xxxx.trycloudflare.com`** link.

---

### D. Run with **Docker**

```bash
docker compose up --build
# Streamlit UI : http://localhost:8501
# FastAPI Docs : http://localhost:8000/docs
```

---

## 5. Trained Model Weights (Stored Outside Git)

GitHub rejects files >100 MB, so `.gitignore` excludes `models/` and `data/processed/`. See `results/models_manifest.json` for full tracking:

| Model | Permanent Cloud Backup | Notes |
| :--- | :--- | :--- |
| **`InLegalBERT` (Phase 5 full: 42.7k, 100 IPC, 5 ep)** | Google Drive: `MyDrive/bns_models/inlegalbert_lsi_full` **&** Kaggle Dataset: `inlegalbert-lsi-full` | **Active live model** (~438 MB). Includes `label_map_ipc.json` (`98/100` decoded) & `threshold.json`. |
| **Platt Calibration (`temperature.json`)** | Local: `models/inlegalbert_charges/temperature.json` *(auto-written by notebook Cell 2)* | `a=1.0847, b=-2.2201`, cuts `ECE` `0.3170 → 0.0291`. |
| **`Legal-LED` (1k `IN-Abs`, 2 ep)** | Kaggle Version #1: `legal_led_inabs.zip` (590.8 MB) | Optional archive (extractive `LegalSummarizer` beat it on ROUGE-1 & speed). |

---

## 6. Presentation Demo PDFs & Key Directories

- **`demo_pdfs/`** — 6 ready-to-upload Indian Police Station-style FIR PDFs for live presentation demos (including sudden quarrel vs murder contrast, survival negation, Magistrate `304A` guard, cyber fraud/forgery, and `JUDGMENT & ORDER` verdict-leakage trap).
- **`src/`** — 4-stage pipeline (`core/`, `stage1_understanding/`, `stage2_graph/`, `stage3_retrieval/`, `stage4_prediction/`, `app/`).
- **`data/`** — `ipc_bns_mapping.json` (57 sections), `seed_cases.json` (50 curated precedents), `legal_lexicon.json`, `eval_firs_20.json`, `eval_firs_50.json`.
- **`scripts/`** — Training, evaluation, corpus builders, plot generator, LaTeX exporter, PDF & notebook generators.
- **`results/`** — Verified JSON/CSV/MD benchmark outputs, `thesis_tables.tex`, `models_manifest.json`, and 6 300-DPI PNG charts under `results/plots/`.
- **`docs/`** — `PROJECT_GUIDE.md` (this file) and `THESIS_VIVA_KIT.md` (12 expected viva Q&As + honest limitations).
- **`notebooks/`** — Unified `bns_legal_predictor_colab.ipynb` (Colab + Kaggle).
- **`tests/`** — 46 automated pytest tests (unit, E2E FastAPI, extraction, temporal guard, statute mask, conformal, scaling).

---

## 7. Quick Troubleshooting

- **Windows `DLL load failed while importing _C` with `torch`:** Use `torch==2.5.1` CPU wheel + `transformers==4.49.0` (verified on Windows 11 / Python 3.12).
- **`InLegalBERT: Inactive` in Streamlit sidebar:** Expected if `models/inlegalbert_charges/` is empty; the pipeline falls back gracefully to Lexicon + Graph + BM25 + 358-def BNS Zero-Shot + Statute Mask (`0.0%` violations).
- **Secrets hygiene:** Demo & `IN-Abs` real case-base require **zero** `HF_TOKEN`. Only re-downloading gated `Exploration-Lab/IL-TUR` needs `HF_TOKEN` inside Colab/Kaggle Secrets — never hardcode or commit tokens.
