"""
Decodes `Exploration-Lab/IL-TUR (lsi)` integer statute IDs into clean IPC section
codes using `data/processed/ilsi_statutes.jsonl`, validated against
`data/ipc_bns_mapping.json`.

Writes:
  - `models/inlegalbert_charges/label_map_ipc.json`   ({"0": "302", "1": "34", ...})
  - `models/inlegalbert_charges/label_map_details.json` (rich IPC/BNS metadata)

Usage:
    python scripts/build_ilsi_label_map.py \
      --statutes-file data/processed/ilsi_statutes.jsonl \
      --mapping-file data/ipc_bns_mapping.json \
      --out-dir models/inlegalbert_charges
"""
import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple


_IPC_CODE_PATTERNS = [
    re.compile(r"\bsection\s+(\d+[a-z]?)\s+of\s+(?:the\s+)?(?:indian\s+penal\s+code|i\.?p\.?c\.?)", re.I),
    re.compile(r"(?:indian\s+penal\s+code|i\.?p\.?c\.?)[\s,\-:/]*(?:section|sec\.?|s\.?)?\s*(\d+[a-z]?)", re.I),
    re.compile(r"\b(?:section|sec\.?)\s*(\d+[a-z]?)\b", re.I),
    re.compile(r"^\s*(\d+[a-z]?)\s*$", re.I),
]

_ACT_HINTS_NON_IPC = re.compile(
    r"\b(cr\.?p\.?c\.?|code\s+of\s+criminal\s+procedure|constitution|evidence\s+act|"
    r"motor\s+vehicles|arms\s+act|ndps|poca|sc/st|negotiable\s+instruments|it\s+act|"
    r"contract\s+act|civil\s+procedure|c\.?p\.?c\.?|limitation\s+act|companies\s+act|"
    r"income[\s\-]tax|customs\s+act|electricity\s+act|prevention\s+of\s+corruption)\b",
    re.I,
)

_IPC_HINT = re.compile(r"\b(indian\s+penal\s+code|i\.?p\.?c\.?|penal\s+code)\b", re.I)


def normalize_ipc_code(code: str) -> str:
    m = re.match(r"^(\d+)([a-z]?)$", code.strip(), re.I)
    if not m:
        return code.strip().upper()
    return f"{m.group(1)}{m.group(2).upper()}"


def extract_ipc_from_statute_record(record: Dict) -> Tuple[Optional[str], str, bool]:
    """
    Returns (ipc_code_or_None, raw_text, is_probably_ipc).
    Inspects flexible column names (`text`, `statute`, `title`, `section`, `name`, `label`).
    """
    parts: List[str] = []
    for key in ("statute", "section", "title", "name", "act", "text", "description", "label"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    if not parts:
        # Fallback: concatenate all string fields except id
        for key, val in record.items():
            if key.lower() != "id" and isinstance(val, str) and val.strip():
                parts.append(val.strip())

    raw = " | ".join(parts)
    if not raw:
        return None, "", False

    is_ipc = bool(_IPC_HINT.search(raw))
    is_other_act = bool(_ACT_HINTS_NON_IPC.search(raw)) and not is_ipc
    if is_other_act:
        return None, raw, False

    for pat in _IPC_CODE_PATTERNS:
        m = pat.search(raw)
        if m:
            code = normalize_ipc_code(m.group(1))
            # If no explicit IPC mention, avoid misclassifying random act sections
            return code, raw, is_ipc or not _ACT_HINTS_NON_IPC.search(raw)
    return None, raw, is_ipc


def _extract_record_id(record: Dict, fallback_idx: int) -> str:
    for key in ("id", "statute_id", "label_id", "labels", "idx"):
        val = record.get(key)
        if val is not None and not isinstance(val, (list, dict)):
            return str(val).strip()
    return str(fallback_idx)


def build_label_map(
    statutes_path: str,
    mapping_path: str,
    out_dir: str,
) -> Dict[str, object]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping_rows = json.load(f)
    ipc_lookup = {normalize_ipc_code(str(r["ipc"])): r for r in mapping_rows}

    records: List[Dict] = []
    with open(statutes_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    label_map_ipc: Dict[str, str] = {}
    details: Dict[str, Dict] = {}
    verified_in_core = 0
    non_ipc_skipped = 0

    for idx, rec in enumerate(records):
        rid = _extract_record_id(rec, idx)
        code, raw, is_ipc = extract_ipc_from_statute_record(rec)
        if not code or not is_ipc:
            non_ipc_skipped += 1
            details[rid] = {
                "ipc": None,
                "bns": None,
                "verified_in_mapping": False,
                "raw_preview": raw[:180],
            }
            continue

        mapped = ipc_lookup.get(code)
        label_map_ipc[rid] = code
        if mapped:
            verified_in_core += 1
        details[rid] = {
            "ipc": code,
            "bns": mapped["bns"] if mapped else None,
            "title": mapped["title"] if mapped else None,
            "verified_in_mapping": bool(mapped),
            "raw_preview": raw[:180],
        }

    os.makedirs(out_dir, exist_ok=True)
    map_path = os.path.join(out_dir, "label_map_ipc.json")
    details_path = os.path.join(out_dir, "label_map_details.json")
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(label_map_ipc, f, indent=2)
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    summary = {
        "total_statutes": len(records),
        "decoded_ipc": len(label_map_ipc),
        "verified_in_core_mapping": verified_in_core,
        "non_ipc_or_unparsed": non_ipc_skipped,
        "columns_seen": sorted({k for r in records[:5] for k in r.keys()}),
        "label_map_path": map_path,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--statutes-file", default="data/processed/ilsi_statutes.jsonl")
    parser.add_argument("--mapping-file", default="data/ipc_bns_mapping.json")
    parser.add_argument("--out-dir", default="models/inlegalbert_charges")
    args = parser.parse_args()

    if not os.path.exists(args.statutes_file):
        raise FileNotFoundError(f"Statutes file not found: {args.statutes_file}")
    build_label_map(args.statutes_file, args.mapping_file, args.out_dir)


if __name__ == "__main__":
    main()
