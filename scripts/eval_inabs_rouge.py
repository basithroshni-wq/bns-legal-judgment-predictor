"""
ROUGE-1 / ROUGE-2 / ROUGE-L benchmark on real Indian Supreme Court judgments (`IN-Abs` test set),
comparing:
  1. Our offline extractive `LegalSummarizer` (0% hallucination, CPU)
  2. Zero-shot `nsi319/legal-led-base-16384` (16k-token Longformer Encoder-Decoder, optional `--with-led`)

Usage (Colab Tesla T4 GPU):
    pip install rouge-score
    python scripts/eval_inabs_rouge.py --test-file data/processed/inabs_test.jsonl --with-led --max-eval 25
"""
import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stage1_understanding.extractor import IngredientExtractor
from src.stage4_prediction.summarizer import LegalSummarizer


def compute_rouge_avg(preds: List[str], refs: List[str]) -> Dict[str, float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1 = r2 = rl = 0.0
    n = max(1, len(preds))
    for p, r in zip(preds, refs):
        sc = scorer.score(r, p)
        r1 += sc["rouge1"].fmeasure
        r2 += sc["rouge2"].fmeasure
        rl += sc["rougeL"].fmeasure
    return {"rouge1": round(100.0 * r1 / n, 2), "rouge2": round(100.0 * r2 / n, 2), "rougeL": round(100.0 * rl / n, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="data/processed/inabs_test.jsonl")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--with-led", action="store_true")
    parser.add_argument("--led-model", default="nsi319/legal-led-base-16384")
    parser.add_argument("--led-label", default="", help="Display label for LED row in summary table")
    parser.add_argument("--led-max-input", type=int, default=4096)
    parser.add_argument("--append-existing", action="store_true", help="Preserve prior rows (e.g. zero-shot LED) in CSV/MD")
    parser.add_argument("--max-eval", type=int, default=25)
    parser.add_argument("--max-sentences", type=int, default=6)
    args = parser.parse_args()

    with open(args.test_file, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][: args.max_eval]

    refs = [r["summary"] for r in rows]
    ext = IngredientExtractor()
    summarizer = LegalSummarizer(max_sentences=args.max_sentences)

    # 1. Offline extractive LegalSummarizer
    t0 = time.perf_counter()
    ext_preds = []
    for r in rows:
        ing = ext.extract(r["document"][:4000])
        sents = summarizer.select_key_sentences(r["document"][:12000], ing, max_sentences=args.max_sentences)
        ext_preds.append(" ".join(sents))
    ext_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
    ext_scores = compute_rouge_avg(ext_preds, refs)
    ext_ratio = sum(len(p.split()) / max(1, len(r["document"].split())) for p, r in zip(ext_preds, rows)) / max(1, len(rows))

    results = [{
        "model": f"LegalSummarizer (extractive, k={args.max_sentences})",
        **ext_scores,
        "compression_pct": round(100.0 * ext_ratio, 1),
        "mean_latency_ms": round(ext_ms, 1),
    }]

    # 2. Optional zero-shot or fine-tuned Legal-LED
    if args.with_led:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        print(f"Loading {args.led_model}...", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(args.led_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.led_model).to(device).eval()

        led_preds = []
        t1 = time.perf_counter()
        for r in rows:
            inputs = tok(r["document"], truncation=True, max_length=args.led_max_input, return_tensors="pt").to(device)
            global_mask = torch.zeros_like(inputs["attention_mask"])
            global_mask[:, 0] = 1
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    global_attention_mask=global_mask,
                    max_new_tokens=220,
                    num_beams=2,
                )
            led_preds.append(tok.decode(out_ids[0], skip_special_tokens=True))
        led_ms = (time.perf_counter() - t1) * 1000.0 / max(1, len(rows))
        led_scores = compute_rouge_avg(led_preds, refs)
        led_ratio = sum(len(p.split()) / max(1, len(r["document"].split())) for p, r in zip(led_preds, rows)) / max(1, len(rows))
        label = args.led_label or f"zero-shot {args.led_model}"
        results.append({
            "model": label,
            **led_scores,
            "compression_pct": round(100.0 * led_ratio, 1),
            "mean_latency_ms": round(led_ms, 1),
        })

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "summarizer_rouge.csv")
    if args.append_existing and os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        seen = {r["model"] for r in results}
        merged = []
        for ex in existing:
            if ex["model"] not in seen and not ex["model"].startswith("LegalSummarizer"):
                merged.append({
                    "model": ex["model"],
                    "rouge1": float(ex["rouge1"]),
                    "rouge2": float(ex["rouge2"]),
                    "rougeL": float(ex["rougeL"]),
                    "compression_pct": float(ex["compression_pct"]),
                    "mean_latency_ms": float(ex["mean_latency_ms"]),
                })
        # Put extractive first, then prior baselines, then new LED row
        results = [results[0]] + merged + results[1:]
    md_lines = [
        f"# IN-Abs Summariser ROUGE Benchmark ({len(rows)} Real Indian SC Judgments)",
        "",
        "| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Compression% | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in results:
        md_lines.append(
            f"| `{row['model']}` | {row['rouge1']} | {row['rouge2']} | {row['rougeL']} | {row['compression_pct']}% | {row['mean_latency_ms']} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    with open(os.path.join(args.out_dir, "summarizer_rouge.md"), "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(os.path.join(args.out_dir, "summarizer_rouge.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "rouge1", "rouge2", "rougeL", "compression_pct", "mean_latency_ms"])
        writer.writeheader()
        writer.writerows(results)
    print("\n" + md_text)


if __name__ == "__main__":
    main()
