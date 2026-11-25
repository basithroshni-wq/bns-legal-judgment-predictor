import pytest
from src.stage2_graph.temporal_guard import TemporalGuard

def test_temporal_guard_blocks_future_cases():
    guard = TemporalGuard()
    precedents = [
        {"case_id": "CASE_PAST", "decision_date": "2018-05-10"},
        {"case_id": "CASE_PRESENT", "decision_date": "2022-01-01"},
        {"case_id": "CASE_FUTURE", "decision_date": "2025-06-15"}
    ]

    # Query date in 2023 should block CASE_FUTURE
    filtered = guard.filter_precedents(precedents, "2023-01-01")
    retained_ids = [c["case_id"] for c in filtered]
    assert "CASE_PAST" in retained_ids
    assert "CASE_PRESENT" in retained_ids
    assert "CASE_FUTURE" not in retained_ids
