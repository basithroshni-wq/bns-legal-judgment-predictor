"""
Decodes `Exploration-Lab/IL-TUR (lsi)` integer statute indices (`0..99`) into
clean IPC section codes using `data/processed/ilsi_statutes.jsonl`, validated
against `data/ipc_bns_mapping.json`.

Note on verified `IL-TUR/lsi` schema:
  - Each row in `ilsi_train/dev/test.jsonl` stores 0-based integer indices `[0..99]`.
  - Row `idx` in `ilsi_statutes.jsonl` has authoritative `id` like `"Section 302"`
    and full IPC statutory text in `text` (which may cross-reference other sections
    or procedural Acts — so we ALWAYS parse `id`/`section` before `text`!).

Writes:
  - `models/inlegalbert_charges/label_map_ipc.json`     ({"0": "2", "5": "34", ...})
  - `models/inlegalbert_charges/label_map_details.json` (rich IPC/BNS metadata)
"""
import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple


_ID_SECTION_RE = re.compile(r"(?:section|sec\.?|s\.?)?\s*(\d+[a-z]?)", re.I)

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
    Prioritizes explicit `id`/`section` fields (e.g. `{"id": "Section 302", "text": "..."}`)
    so cross-references inside the statute body never override the statute's own number.
    """
    raw_id = str(record.get("id", "")).strip()
    raw_text = str(record.get("text") or record.get("description") or "").strip()

    # Case 1: authoritative `id` like "Section 302" or "Section 304A" (IL-TUR/lsi format)
    if raw_id and re.match(r"^(?:section|sec\.?|s\.?)\s*\d+[a-z]?$", raw_id, re.I):
        m = _ID_SECTION_RE.search(raw_id)
        if m:
            code = normalize_ipc_code(m.group(1))
            return code, f"{raw_id} | {raw_text}" if raw_text else raw_id, True

    # Case 2: generic schema (`statute`, `section`, `title`, `text`, ...)
    parts: List[str] = []
    for key in ("statute", "section", "title", "name", "act", "text", "description", "label"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    if not parts:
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
            return code, raw, is_ipc or not _ACT_HINTS_NON_IPC.search(raw)
    return None, raw, is_ipc


def _extract_label_key(record: Dict, row_idx: int) -> str:
    """
    For IL-TUR/lsi (`id: "Section X"`), training labels are 0-based integer row indices.
    For numeric-id fixtures (`id: 0`), use the numeric id directly.
    """
    raw_id = record.get("id")
    if isinstance(raw_id, int):
        return str(raw_id)
    if isinstance(raw_id, str) and raw_id.strip().isdigit():
        return raw_id.strip()
    for key in ("statute_id", "label_id", "idx"):
        val = record.get(key)
        if val is not None and not isinstance(val, (list, dict)):
            return str(val).strip()
    return str(row_idx)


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
        key = _extract_label_key(rec, idx)
        code, raw, is_ipc = extract_ipc_from_statute_record(rec)
        if not code or not is_ipc:
            non_ipc_skipped += 1
            details[key] = {
                "ipc": None,
                "bns": None,
                "statute_id": rec.get("id"),
                "verified_in_mapping": False,
                "raw_preview": raw[:180],
            }
            continue

        mapped = ipc_lookup.get(code)
        label_map_ipc[key] = code
        if mapped:
            verified_in_core += 1
        details[key] = {
            "ipc": code,
            "bns": mapped["bns"] if mapped else None,
            "title": mapped["title"] if mapped else None,
            "statute_id": rec.get("id"),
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
