"""
Corpus ingestion utility for converting real Indian criminal court datasets
(e.g., ILDC / ILSI / Indian Kanoon CSV or JSONL exports) into CaseBaseLegalKG format
with automatic facts/verdict leakage stripping and strict temporal splitting.

Usage:
    python scripts/import_corpus.py --input raw_cases.jsonl --out-dir data/imported
"""
import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.ipc_bns_aligner import IPC_BNS_Aligner
from src.stage1_understanding.extractor import IngredientExtractor

_VERDICT_MARKERS = re.compile(
    r"(?i)\b(final order|held:|we accordingly|appeal is (?:dismissed|allowed)|"
    r"convicted under section|sentenced to undergo|order passed|result of appeal)\b"
)
_SECTION_RE = re.compile(r"(?i)(?:sec(?:tion)?\.?\s*|s\.?\s*)([0-9]{2,3}[A-Z]?)\b")


def strip_verdict_leakage(text: str) -> str:
    """Truncates verdict/sentencing sections so only pre-verdict factual text enters the case-base."""
    m = _VERDICT_MARKERS.search(text or "")
    if m and m.start() > 100:
        return text[: m.start()].strip()
    return (text or "").strip()


def normalize_sections(raw_sections: Any, aligner: IPC_BNS_Aligner) -> List[str]:
    """Normalizes section mentions against data/ipc_bns_mapping.json."""
    if isinstance(raw_sections, list):
        tokens = [str(s) for s in raw_sections]
    elif isinstance(raw_sections, str):
        found = _SECTION_RE.findall(raw_sections)
        tokens = found if found else [p.strip() for p in re.split(r"[,;/]", raw_sections) if p.strip()]
    else:
        return []

    out = []
    for tok in tokens:
        clean = tok.strip().upper().replace("IPC", "").replace("SEC", "").replace(".", "").strip()
        if aligner.get_by_ipc(clean) and clean not in out:
            out.append(clean)
    return out


def infer_sentence_bucket(years: float) -> str:
    if years < 1:
        return "under_1"
    if years < 3:
        return "1_3"
    if years < 7:
        return "3_7"
    if years < 10:
        return "7_10"
    if years < 20:
        return "10_plus"
    return "life"


def load_raw_records(path: str) -> List[Dict[str, Any]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    if ext == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        return data if isinstance(data, list) else []


def main():
    parser = argparse.ArgumentParser(description="Import Indian criminal court corpus with leakage guard and temporal split.")
    parser.add_argument("--input", required=True, help="Path to CSV, JSON, or JSONL input file")
    parser.add_argument("--out-dir", default="data/imported", help="Output directory for split JSON files")
    parser.add_argument("--train-cutoff", default="2022-01-01", help="Cases strictly before this date -> case_base_train.json")
    parser.add_argument("--val-cutoff", default="2024-01-01", help="Cases before this date -> val.json; >= -> test.json")
    args = parser.parse_args()

    aligner = IPC_BNS_Aligner()
    extractor = IngredientExtractor()
    raw = load_raw_records(args.input)

    train_base, val_set, test_set = [], [], []
    skipped = 0

    for idx, row in enumerate(raw):
        raw_text = str(row.get("facts_text") or row.get("text") or row.get("facts") or "")
        facts = strip_verdict_leakage(raw_text)
        ipc_secs = normalize_sections(row.get("ipc_charges") or row.get("sections") or row.get("labels"), aligner)
        if not facts or not ipc_secs:
            skipped += 1
            continue

        decision_date = str(row.get("decision_date") or row.get("date") or "2020-01-01")[:10]
        try:
            years = float(row.get("imprisonment_years") or 3.0)
        except ValueError:
            years = 3.0

        ing = extractor.extract(facts)
        bounds = aligner.get_aggregate_bounds(ipc_secs)
        record = {
            "case_id": str(row.get("case_id") or f"CORPUS_{idx:05d}"),
            "source": "external_corpus",
            "title": str(row.get("title") or f"Imported Case {idx}"),
            "decision_date": decision_date,
            "facts_text": facts,
            "ingredients": ing.model_dump(exclude={"evidence_spans", "extraction_confidence"}),
            "ground_truth": {
                "ipc_charges": ipc_secs,
                "bns_charges": aligner.map_ipc_to_bns(ipc_secs),
                "imprisonment_bucket": str(row.get("imprisonment_bucket") or infer_sentence_bucket(years)),
                "imprisonment_years": years,
                "fine_bucket": str(row.get("fine_bucket") or "10k_50k"),
                "bailable": bounds["bailable"],
                "cognizable": bounds["cognizable"],
                "court_tier": bounds["court_tier"],
            },
        }

        if decision_date < args.train_cutoff:
            train_base.append(record)
        elif decision_date < args.val_cutoff:
            val_set.append(record)
        else:
            test_set.append(record)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, subset in [("case_base_train.json", train_base), ("val.json", val_set), ("test.json", test_set)]:
        out_path = os.path.join(args.out_dir, name)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(subset, f, indent=2)
        print(f"Wrote {len(subset)} records -> {out_path}")
    print(f"Skipped {skipped} records missing facts or mapped IPC sections.")


if __name__ == "__main__":
    main()
