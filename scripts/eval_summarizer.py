import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline


def run_summary_eval():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base_dir, "data", "eval_firs_20.json"), "r", encoding="utf-8") as f:
        cases = json.load(f)

    pipe = LegalJudgementPredictorPipeline()
    total_sents = grounded_sents = 0
    ratios = []
    retentions = []
    latencies = []

    for c in cases:
        norm_src = re.sub(r"\s+", " ", c["fir_text"]).strip()
        t0 = time.perf_counter()
        report = pipe.predict(c["fir_text"], query_date=c["query_date"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

        for s in report.key_sentences:
            total_sents += 1
            if s in norm_src:
                grounded_sents += 1

        src_words = max(1, len(c["fir_text"].split()))
        sum_words = len(report.case_summary.split())
        ratios.append(sum_words / src_words)

        # Check key extracted raw values appear in structured executive_brief
        brief_str = json.dumps(report.executive_brief).lower()
        checks = 0
        kept = 0
        ing = report.extracted_ingredients or {}
        for k in ("weapon_category", "injury_severity"):
            if ing.get(k) and ing[k] != "none":
                checks += 1
                if str(ing[k]).lower() in brief_str or str(ing.get("weapon_raw", "")).lower() in brief_str:
                    kept += 1
        checks += 1
        if f"\"death_caused\": {str(bool(ing.get('death_caused'))).lower()}" in brief_str:
            kept += 1
        retentions.append(kept / max(1, checks))

    print("=" * 64)
    print("GROUNDED LEGAL SUMMARISER EVALUATION (20 DETAILED FIRs)")
    print("=" * 64)
    print(f"Verbatim Sentence Grounding : {grounded_sents}/{total_sents} ({100.0*grounded_sents/max(1,total_sents):.1f}%)")
    print(f"Mean Compression Ratio      : {100.0*sum(ratios)/len(ratios):.1f}% of source words")
    print(f"Structured Fact Retention   : {100.0*sum(retentions)/len(retentions):.1f}%")
    print(f"Mean End-to-End Latency     : {sum(latencies)/len(latencies):.1f} ms")


if __name__ == "__main__":
    run_summary_eval()
