"""
Downloads compact open-source Indian legal datasets from HuggingFace Hub into data/raw/
and saves normalized subsets into data/processed/.

Verified open-source sources:
  - Exploration-Lab/IL-TUR (lsi: Indian Legal Statute Identification / ILSI)
  - Yashaswat/Indian-Legal-Text-ABS (IN-Abs style abstractive legal summaries)
  - navaneeth005/BNS_definitions & GSMS-B/indian-law-ipc-to-bns-ipc-bns

Usage (Colab / Kaggle or local with internet):
    pip install datasets
    python scripts/download_open_datasets.py --subset ilsi inabs bns --max-samples 3000
"""
import argparse
import json
import os
import sys


def download_ilsi(out_dir: str, max_samples: int) -> None:
    from datasets import load_dataset

    print("Downloading Exploration-Lab/IL-TUR (lsi / ILSI)...", flush=True)
    try:
        ds = load_dataset("Exploration-Lab/IL-TUR", "lsi")
    except Exception as exc:
        print(
            f"  Skipped IL-TUR (gated dataset on HuggingFace; requires HF_TOKEN login): {exc}",
            flush=True,
        )
        return
    for split in ds.keys():
        rows = []
        subset = ds[split].select(range(min(len(ds[split]), max_samples)))
        for item in subset:
            text = item.get("text")
            if isinstance(text, list):
                text = "\n".join(str(t) for t in text)
            labels = item.get("labels") or item.get("label") or []
            if text and labels is not None:
                rows.append({"id": str(item.get("id", len(rows))), "text": str(text), "labels": labels})
        out_path = os.path.join(out_dir, f"ilsi_{split}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Saved {len(rows)} rows -> {out_path}", flush=True)


def download_inabs(out_dir: str, max_samples: int) -> None:
    from datasets import load_dataset

    print("Downloading Yashaswat/Indian-Legal-Text-ABS (IN-Abs)...", flush=True)
    ds = load_dataset("Yashaswat/Indian-Legal-Text-ABS")
    for split in ds.keys():
        rows = []
        subset = ds[split].select(range(min(len(ds[split]), max_samples)))
        for item in subset:
            doc = item.get("document") or item.get("text") or item.get("judgement") or ""
            summ = item.get("summary") or item.get("abstract") or ""
            if doc and summ:
                rows.append({"document": str(doc), "summary": str(summ)})
        out_path = os.path.join(out_dir, f"inabs_{split}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Saved {len(rows)} rows -> {out_path}", flush=True)


def download_bns(out_dir: str, max_samples: int) -> None:
    from datasets import load_dataset

    print("Downloading navaneeth005/BNS_definitions...", flush=True)
    try:
        ds = load_dataset("navaneeth005/BNS_definitions")
        split = list(ds.keys())[0]
        rows = [dict(x) for x in ds[split].select(range(min(len(ds[split]), max_samples)))]
        out_path = os.path.join(out_dir, "bns_definitions.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(rows)} BNS definitions -> {out_path}", flush=True)
    except Exception as exc:
        print(f"  Warning: Could not download BNS_definitions ({exc})", flush=True)

    print("Downloading GSMS-B/indian-law-ipc-to-bns-ipc-bns...", flush=True)
    try:
        ds2 = load_dataset("GSMS-B/indian-law-ipc-to-bns-ipc-bns")
        split2 = list(ds2.keys())[0]
        rows2 = [dict(x) for x in ds2[split2].select(range(min(len(ds2[split2]), max_samples)))]
        out_path2 = os.path.join(out_dir, "ipc_to_bns_hf.json")
        with open(out_path2, "w", encoding="utf-8") as f:
            json.dump(rows2, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(rows2)} IPC->BNS records -> {out_path2}", flush=True)
    except Exception as exc:
        print(f"  Warning: Could not download GSMS-B IPC->BNS ({exc})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", nargs="+", default=["ilsi", "inabs", "bns"], choices=["ilsi", "inabs", "bns"])
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--max-samples", type=int, default=3000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    try:
        import datasets  # noqa: F401
    except ImportError:
        print("Install HuggingFace datasets first: pip install datasets")
        sys.exit(1)

    if "ilsi" in args.subset:
        download_ilsi(args.out_dir, args.max_samples)
    if "inabs" in args.subset:
        download_inabs(args.out_dir, args.max_samples)
    if "bns" in args.subset:
        download_bns(args.out_dir, args.max_samples)


if __name__ == "__main__":
    main()
