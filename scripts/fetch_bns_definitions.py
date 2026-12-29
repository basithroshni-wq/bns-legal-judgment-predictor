"""
Fetches the ungated 358-section `navaneeth005/BNS_definitions` dataset from
HuggingFace Hub into `data/processed/bns_definitions.json` (no HF_TOKEN needed).

Uses the lightweight HuggingFace Datasets Server HTTP API (`requests` only) so
it runs cleanly on CPU laptops without installing the full `datasets` package.

Usage:
    python scripts/fetch_bns_definitions.py
"""
import json
import os
import sys
import requests

DATASET = "navaneeth005/BNS_definitions"
OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "processed", "bns_definitions.json",
)


def fetch_all_rows(dataset: str = DATASET, split: str = "train", page_size: int = 100):
    rows = []
    offset = 0
    while True:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split={split}&offset={offset}&length={page_size}"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            row = item.get("row")
            if isinstance(row, dict):
                rows.append(row)
        total = payload.get("num_rows_total", len(rows))
        offset += len(batch)
        if offset >= total:
            break
    return rows


def main():
    rows = fetch_all_rows()
    if not rows:
        print("Error: No rows returned from HuggingFace datasets-server.", file=sys.stderr)
        sys.exit(1)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(rows)} official BNS definitions -> {OUT_PATH}")


if __name__ == "__main__":
    main()
