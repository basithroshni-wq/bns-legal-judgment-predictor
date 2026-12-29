"""
Generates a clean, self-contained Google Colab GPU notebook:
`notebooks/bns_legal_predictor_colab.ipynb`

Usage:
    python scripts/create_colab_notebook.py
"""
import json
import os


def md_cell(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").split("\n")]}


def code_cell(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def main():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": [
            md_cell("""
# BNS-Aware, Statute-Constrained Legal Judgment Predictor — Google Colab Notebook
**M.Tech Project | Indian Criminal Law (IPC 1860 ↔ BNS 2024)**

Runs the full 4-stage neuro-symbolic pipeline on free **Colab Tesla T4 GPU** (or CPU):
1. Setup & clone repo from GitHub
2. Optional: Mount Google Drive to load your saved **`InLegalBERT` (`inlegalbert_lsi_full`)** weights
3. Fetch all **358** official BNS definitions (ungated — no token required)
4. Run full **`pytest`** test suite (**43/43** tests)
5. Run **50-FIR adversarial benchmark** & **700 messy FIR stress test**
6. Generate & preview **6 presentation FIR PDFs** + **4 300-DPI thesis plots**
7. Optional: Run **post-hoc temperature scaling** (`calibrate_temperature_iltur.py`, ~3 min on T4) to cut `ECE = 0.317`
8. Launch **live Streamlit web demo** in your browser via `cloudflared` tunnel
"""),
            code_cell("""
# 1. Check GPU, install dependencies, clone repo
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q POT networkx pydantic scipy numpy pypdf pymupdf rank-bm25 python-docx streamlit fastapi uvicorn httpx pytest matplotlib requests transformers accelerate rouge-score datasets
!rm -rf /content/bns && git clone --depth 1 https://github.com/basithroshni-wq/bns-legal-judgment-predictor.git /content/bns
%cd /content/bns
!git log -1 --oneline
"""),
            code_cell("""
# 2. Fetch all 358 official BNS definitions (ungated, zero HF_TOKEN needed)
!python scripts/fetch_bns_definitions.py

# Optional: Mount Google Drive to enable LIVE InLegalBERT (42.7k trained, 98 IPC decoded)
import os, shutil
USE_DRIVE_WEIGHTS = True  # Set False to run fast CPU/lexicon-only mode
if USE_DRIVE_WEIGHTS:
    from google.colab import drive
    drive.mount('/content/drive')
    src = '/content/drive/MyDrive/bns_models/inlegalbert_lsi_full'
    dst = '/content/bns/models/inlegalbert_charges'
    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print('Loaded InLegalBERT weights ->', sorted(os.listdir(dst)))
    else:
        print('Drive backup not found at', src, '— running without neural head.')
"""),
            code_cell("""
# 3. Run full automated pytest suite (all 43 tests)
!pytest -v tests/
"""),
            code_cell("""
# 4. Run 50-FIR adversarial benchmark + 700 messy FIR stress test
!python scripts/eval_50_firs.py
!python scripts/eval_700_messy_firs.py
"""),
            code_cell("""
# 5. Generate 6 presentation-ready FIR PDFs and test PDF ingestion end-to-end
!python scripts/generate_demo_pdfs.py
import os, sys
sys.path.insert(0, '/content/bns')
from src.pipeline import LegalJudgementPredictorPipeline

pipe = LegalJudgementPredictorPipeline()
print('InLegalBERT active:', pipe.neural_head.available, '| BNS defs:', len(pipe.bns_zero_shot.entries))
for fn in sorted(os.listdir('demo_pdfs')):
    if fn.endswith('.pdf'):
        rep = pipe.predict_from_pdf(os.path.join('demo_pdfs', fn))
        print(f"\\n--- {fn} ---")
        print(f"  IPC: {rep.ipc_charges}  |  BNS: {rep.bns_charges}  |  Bucket: {rep.imprisonment_bucket} ({rep.court_tier})")
        print(f"  Conformal Set: {rep.sentence_prediction_set}  |  Verdict Stripped: {rep.verdict_text_stripped}")
        print(f"  Zero-Shot BNS: {[(m['bns_section'], m['title'][:32]) for m in rep.zero_shot_bns_matches]}")
"""),
            code_cell("""
# 6. Optional: Post-hoc Temperature Scaling on IL-TUR/lsi (~3 min on T4, zero retraining)
# Requires HF_TOKEN in Colab Secrets (Key icon in left sidebar) because IL-TUR is gated.
RUN_TEMP_SCALING = False
if RUN_TEMP_SCALING:
    from google.colab import userdata
    tok = userdata.get('HF_TOKEN')
    assert tok, 'Add HF_TOKEN to Colab Secrets first!'
    os.environ['HF_TOKEN'] = tok
    os.environ['HUGGINGFACE_HUB_TOKEN'] = tok
    del tok
    !python scripts/download_open_datasets.py --subset ilsi --max-samples 50000
    !python scripts/calibrate_temperature_iltur.py --model-dir models/inlegalbert_charges
    !cp models/inlegalbert_charges/temperature.json /content/drive/MyDrive/bns_models/inlegalbert_lsi_full/
"""),
            code_cell("""
# 7. Display all 4 publication-ready 300-DPI thesis plots inline
!python scripts/generate_thesis_plots.py
from IPython.display import Image, display
for name in ['inlegalbert_training_curve.png', 'ablation_comparison.png', 'conformal_coverage_ece.png', 'summarizer_rouge.png']:
    p = os.path.join('results/plots', name)
    if os.path.exists(p):
        print(name)
        display(Image(filename=p, width=900))
"""),
            code_cell("""
# 8. Launch live Streamlit web demo via Cloudflare quick tunnel (optional)
LAUNCH_STREAMLIT = False
if LAUNCH_STREAMLIT:
    import subprocess, time, re
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared && chmod +x /tmp/cloudflared
    st_proc = subprocess.Popen(['streamlit', 'run', 'src/app/streamlit_app.py', '--server.headless', 'true', '--server.port', '8501'])
    time.sleep(4)
    cf = subprocess.Popen(['/tmp/cloudflared', 'tunnel', '--url', 'http://localhost:8501'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in cf.stdout:
        m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)
        if m:
            print('\\nLIVE DEMO URL:', m.group(0))
            break
"""),
        ],
    }

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(base_dir, "notebooks", "bns_legal_predictor_colab.ipynb")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Created Colab notebook -> {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
