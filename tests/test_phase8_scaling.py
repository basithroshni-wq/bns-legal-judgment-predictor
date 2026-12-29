import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_real_case_base import extract_ipc_sections, extract_sentence_bucket
from src.core.ipc_bns_aligner import IPC_BNS_Aligner
from src.pipeline import LegalJudgementPredictorPipeline
from src.stage2_graph.case_base_kg import CaseBaseLegalKG


def test_real_corpus_extraction_helpers():
    aligner = IPC_BNS_Aligner()
    sample = (
        "The appellant was convicted under Section 302 and Section 34 of the Indian Penal Code "
        "and sentenced to undergo imprisonment for life."
    )
    secs = extract_ipc_sections(sample, aligner)
    assert "302" in secs
    bucket, years, src = extract_sentence_bucket(sample, secs, aligner)
    assert bucket == "life"
    assert src == "extracted_from_verdict"


def test_case_base_merges_multiple_corpora_without_duplicates(tmp_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seed_path = os.path.join(base_dir, "data", "seed_cases.json")
    seeds = json.loads(open(seed_path, encoding="utf-8").read())
    dup_and_new = [seeds[0], {**seeds[0], "case_id": "EXTRA_0001", "source": "inabs_sc_real"}]
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps(dup_and_new), encoding="utf-8")

    kg = CaseBaseLegalKG(seed_path, extra_paths=[str(extra)])
    assert len(kg.raw_cases) == len(seeds) + 1
    assert kg.source_counts.get("inabs_sc_real") == 1


def test_two_stage_coarse_to_fine_retrieval_activates_above_80(tmp_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seed_path = os.path.join(base_dir, "data", "seed_cases.json")
    seeds = json.loads(open(seed_path, encoding="utf-8").read())
    expanded = []
    for i in range(95):
        c = dict(seeds[i % len(seeds)])
        c["case_id"] = f"LARGE_{i:04d}"
        c["source"] = "test_large"
        expanded.append(c)
    large_path = tmp_path / "large.json"
    large_path.write_text(json.dumps(expanded), encoding="utf-8")

    pipe = LegalJudgementPredictorPipeline(seed_cases_path=str(large_path), coarse_top_n=25)
    pipe.neural_head.available = False
    rep = pipe.predict(
        "Accused armed with sharp axe ambushed victim due to old enmity causing death.",
        query_date="2024-08-15",
    )
    assert "302" in rep.ipc_charges
    allowed = pipe.aligner.get_allowed_imprisonment_buckets(rep.ipc_charges)
    assert rep.imprisonment_bucket in allowed
