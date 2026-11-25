import pytest
from src.pipeline import LegalJudgementPredictorPipeline

@pytest.fixture(scope="module")
def pipeline():
    return LegalJudgementPredictorPipeline()

def test_pipeline_murder_scenario(pipeline):
    fir = "Accused armed with a sharp iron axe waited in ambush and struck repeated fatal blows to the head of the victim, causing immediate death."
    report = pipeline.predict(fir, query_date="2024-08-01")

    assert "302" in report.ipc_charges or "34" in report.ipc_charges
    assert any("103" in s for s in report.bns_charges) or any("3(5)" in s for s in report.bns_charges)
    assert report.imprisonment_bucket in ["10_plus", "life", "death"]
    assert report.bailable is False
    assert report.cognizable is True
    assert report.court_tier == "Sessions"
    assert report.confidence_score > 0.5
    assert report.nearest_miss is not None

def test_pipeline_culpable_homicide_quarrel(pipeline):
    fir = "A sudden heated quarrel erupted between neighbors. In the heat of passion without premeditation, accused picked up a wooden stick and struck the victim head causing intracranial death."
    report = pipeline.predict(fir, query_date="2024-08-01")

    assert report.bailable is False
    assert report.cognizable is True
    assert report.case_summary != ""

def test_pipeline_rash_driving(pipeline):
    fir = "Accused driving a heavy SUV at excessive speed under intoxication jumped the red signal on Outer Ring Road, ramming into a motorcycle and killing the rider instantaneously on impact."
    report = pipeline.predict(fir, query_date="2024-08-01")

    assert "304A" in report.ipc_charges
    assert any("106" in s for s in report.bns_charges)
    assert report.court_tier == "Magistrate"
