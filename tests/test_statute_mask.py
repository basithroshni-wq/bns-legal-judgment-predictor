import pytest
from src.core.ipc_bns_aligner import IPC_BNS_Aligner, BUCKET_RANGES
from src.stage4_prediction.statute_mask import StatuteConstraintMasker

def test_statute_masker_guarantees_zero_violations():
    aligner = IPC_BNS_Aligner()
    masker = StatuteConstraintMasker(aligner)

    # 1. Test Murder (IPC 302): Statutory range min 20 years to Life/Death
    # An unconstrained neural model might erroneously predict 'under_1'
    res = masker.mask_and_constrain(["302"], raw_bucket="under_1")
    assert res["was_statutory_violation_corrected"] is True
    assert res["final_imprisonment_bucket"] in ["10_plus", "life", "death"]
    assert "BNS 103(1)" in res["charge_titles"][0]
    assert res["bailable"] is False
    assert res["cognizable"] is True

    # 2. Test Theft (IPC 379): Statutory maximum is 3 years
    # An unconstrained neural model might erroneously predict 'life'
    res_theft = masker.mask_and_constrain(["379"], raw_bucket="life")
    assert res_theft["was_statutory_violation_corrected"] is True
    assert res_theft["final_imprisonment_bucket"] in ["under_1", "1_3"]
    assert "3_7" not in res_theft["allowed_buckets"]
    assert res_theft["community_service"] is True

    # 3. Derivative sections (IPC 34) must not escalate minor offences to Life/Sessions
    res_theft_34 = masker.mask_and_constrain(["379", "34"], raw_bucket="life")
    assert res_theft_34["max_years"] == 3
    assert res_theft_34["court_tier"] == "Magistrate"
    assert res_theft_34["final_imprisonment_bucket"] in ["under_1", "1_3"]

    # 4. Murder (IPC 302): min 20 years must exclude '10_plus'
    assert "10_plus" not in res["allowed_buckets"]
    assert "life" in res["allowed_buckets"]
    assert "death" in res["allowed_buckets"]

    # 5. IPC 394 and 397 map to distinct BNS sections (no overwrite)
    assert aligner.get_by_ipc("394").bns == "309(6)"
    assert aligner.get_by_ipc("397").bns == "311"
    assert aligner.get_by_bns("309(6)").ipc == "394"
    assert aligner.get_by_bns("311").ipc == "397"

    # 6. Test In-range prediction (no correction needed)
    res_ok = masker.mask_and_constrain(["304"], raw_bucket="7_10")
    assert res_ok["was_statutory_violation_corrected"] is False
    assert res_ok["final_imprisonment_bucket"] == "7_10"

def test_exhaustive_section_compliance():
    """Verify that every section in the 52-section database has non-empty valid buckets."""
    aligner = IPC_BNS_Aligner()
    for ipc_code, statute in aligner.by_ipc.items():
        allowed = aligner.get_allowed_imprisonment_buckets([ipc_code])
        assert len(allowed) > 0, f"Section {ipc_code} produced no allowed buckets"
        # Verify allowed buckets do not exceed statute ceiling
        for b in allowed:
            low, _ = BUCKET_RANGES[b]
            assert low <= statute.max_years, f"Bucket {b} low ({low}) strictly exceeds max {statute.max_years} for IPC {ipc_code}"
