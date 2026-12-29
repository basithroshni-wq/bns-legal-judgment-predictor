"""
Generates a clean, unified, self-contained Google Colab & Kaggle GPU notebook:
`notebooks/bns_legal_predictor_colab.ipynb`

Includes Phase 8 features:
  - Auto-detects Google Colab vs. Kaggle runtime
  - Loads `inlegalbert_lsi_full` from Google Drive (Colab) or attached Dataset (Kaggle)
  - Writes calibrated Platt scaling params (`a=1.0847, b=-2.2201`, ECE=0.0291) automatically
  - Fetches all 358 official BNS definitions (zero HF_TOKEN needed)
  - Builds 451 real Indian SC criminal precedents + 112 held-out eval cases (IN-Abs, zero token)
  - Runs 46/46 pytest, 50-FIR, 700-messy-FIR, real-to-real scaling benchmark, 6 PDF demos, 6 plots
  - Optional one-click Streamlit live web UI via Cloudflare tunnel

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
# BNS-Aware, Statute-Constrained Legal Judgment Predictor — Colab & Kaggle Notebook
**M.Tech Project | Indian Criminal Law (IPC 1860 ↔ BNS 2024) | Final Phase 8**

Works seamlessly on **BOTH Google Colab AND Kaggle** (CPU or free T4 GPU — zero `HF_TOKEN` needed for demo!):
1. Auto-detects Colab vs. Kaggle, installs dependencies, clones latest GitHub repo
2. Fetches all **358** official BNS definitions (ungated)
3. Auto-loads your saved **`InLegalBERT` (`inlegalbert_lsi_full`)** from Drive (Colab) or attached Dataset (Kaggle) + applies **Platt scaling (`ECE = 0.0291`)**
4. Builds **`451` real Indian Supreme Court criminal precedents** (+ `50` curated = **`501` precedents**) from ungated `IN-Abs`
5. Runs **46/46 pytest**, **6 demo PDFs**, **50-FIR**, **700-messy-FIR**, and **real-to-real SC scaling** benchmarks
6. Displays all **6 publication-ready 300-DPI thesis plots** inline
7. Optional: Launch **live interactive Streamlit UI** via public Cloudflare tunnel
"""),
            code_cell("""
# 1. Environment check, install packages, clone latest repo
import os, glob, shutil
IN_KAGGLE = os.path.isdir('/kaggle')
BASE = '/kaggle/working/bns' if IN_KAGGLE else '/content/bns'
print('Runtime:', 'Kaggle' if IN_KAGGLE else 'Google Colab', '| Target:', BASE)

!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "CPU mode (works fine!)"
!pip install -q POT networkx pydantic scipy numpy pypdf pymupdf rank-bm25 python-docx streamlit fastapi uvicorn httpx pytest matplotlib requests transformers accelerate
!rm -rf {BASE} && git clone --depth 1 https://github.com/basithroshni-wq/bns-legal-judgment-predictor.git {BASE}
%cd {BASE}
!git log -1 --oneline
"""),
            code_cell("""
# 2. Fetch 358 official BNS definitions (ungated, no token required)
!python scripts/fetch_bns_definitions.py

# Auto-load fine-tuned InLegalBERT weights (from Kaggle Input OR Google Drive)
import json
dst = os.path.join(BASE, 'models', 'inlegalbert_charges')
os.makedirs(dst, exist_ok=True)
loaded_from = None

if IN_KAGGLE:
    hits = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/model.safetensors', recursive=True)]
    if hits:
        src = hits[0]
        for fn in os.listdir(src):
            fp = os.path.join(src, fn)
            if os.path.isfile(fp):
                shutil.copy2(fp, os.path.join(dst, fn))
        loaded_from = src
else:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        src = '/content/drive/MyDrive/bns_models/inlegalbert_lsi_full'
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            loaded_from = src
    except Exception as e:
        print('Drive mount skipped:', e)

if loaded_from:
    # Apply verified Phase 8 Platt calibration (cuts IL-TUR 10-bin ECE from 0.3170 -> 0.0291)
    with open(os.path.join(dst, 'temperature.json'), 'w') as f:
        json.dump({'method': 'platt_scaling', 'platt_a': 1.0847, 'platt_b': -2.2201, 'temperature': 0.9219, 'calibrated_threshold': 0.2, 'ece_10bin': 0.0291}, f, indent=2)
    print('Loaded Platt-calibrated InLegalBERT from:', loaded_from)
    print('Files:', sorted(os.listdir(dst)))
else:
    print('No InLegalBERT weights attached — running cleanly in fast lexicon+graph+BM25+zero-shot mode.')
"""),
            code_cell("""
# 3. Build 451 real Indian SC criminal precedents + 112 held-out eval cases (ungated IN-Abs, ~2 min)
!python scripts/build_real_case_base.py --max-train 1000 --max-eval 120 --scan-train 3599
"""),
            code_cell("""
# 4. Run full automated pytest suite (46 tests)
!pytest -v tests/
"""),
            code_cell("""
# 5. Test all 6 presentation FIR PDFs end-to-end (using 501 combined precedents!)
import sys
sys.path.insert(0, BASE)
from src.pipeline import LegalJudgementPredictorPipeline

real_path = os.path.join(BASE, 'data', 'processed', 'real_case_base_train.json')
pipe = LegalJudgementPredictorPipeline(extra_cases_paths=[real_path] if os.path.exists(real_path) else None)
print(f"Case-Base: {len(pipe.case_base.raw_cases)} precedents {pipe.case_base.source_counts}")
print(f"InLegalBERT: {pipe.neural_head.available} (Platt a={pipe.neural_head.platt_a}, b={pipe.neural_head.platt_b}) | BNS defs: {len(pipe.bns_zero_shot.entries)}")

for fn in sorted(os.listdir('demo_pdfs')):
    if fn.endswith('.pdf'):
        r = pipe.predict_from_pdf(os.path.join('demo_pdfs', fn))
        print(f"\\n--- {fn} ---")
        print(f"  IPC: {r.ipc_charges}  |  BNS: {r.bns_charges}  |  {r.imprisonment_bucket.upper()} ({r.court_tier})  |  Stripped: {r.verdict_text_stripped}")
        print(f"  Conformal Set: {r.sentence_prediction_set}  |  Zero-Shot BNS: {[(m['bns_section'], m['title'][:30]) for m in r.zero_shot_bns_matches]}")
"""),
            code_cell("""
# 6. Run benchmarks (uncomment any you want to re-run live)
!python scripts/eval_50_firs.py
# !python scripts/eval_700_messy_firs.py
# !python scripts/eval_real_vs_seed.py --max-eval 112
"""),
            code_cell("""
# 7. Generate & display all 6 publication-ready 300-DPI thesis plots inline
!python scripts/generate_thesis_plots.py
from IPython.display import Image, display
for name in [
    'inlegalbert_training_curve.png',
    'ablation_comparison.png',
    'conformal_coverage_ece.png',
    'conformal_before_after_temp.png',
    'corpus_scaling_comparison.png',
    'summarizer_rouge.png',
]:
    p = os.path.join('results/plots', name)
    if os.path.exists(p):
        print('===', name, '===')
        display(Image(filename=p, width=900))
"""),
            code_cell("""
# 8. Launch live interactive Streamlit web demo via Cloudflare quick tunnel (enabled by default!)
LAUNCH_STREAMLIT = True  # Opens a public HTTPS URL to your full live Streamlit app!
if LAUNCH_STREAMLIT:
    import subprocess, time, re
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared && chmod +x /tmp/cloudflared
    st_proc = subprocess.Popen(['streamlit', 'run', 'src/app/streamlit_app.py', '--server.headless', 'true', '--server.port', '8501'])
    time.sleep(5)
    cf = subprocess.Popen(['/tmp/cloudflared', 'tunnel', '--url', 'http://localhost:8501'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in cf.stdout:
        m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)
        if m:
            print('\\n>>> OPEN LIVE STREAMLIT DEMO:', m.group(0))
            print('(Keep this cell running while presenting; stop cell to close tunnel.)')
            break
"""),
        ],
    }

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(base_dir, "notebooks", "bns_legal_predictor_colab.ipynb")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Updated unified Colab/Kaggle notebook -> {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
