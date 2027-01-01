import pytest
from tools.v13 import a7_cycle as c
from tools.v13.a7_review import verify


def test_replay():
    r = verify()
    assert r["prior"] == 165 and r["proof_epd"] == 384
    assert r["human_elo"] is None and r["release"] == "HOLD"
    assert r["campaigns"][-1]["without_random"]["score"] == 31 / 64


def test_cohort_fail_closed():
    assert c.permit(False, "bad", [], None) is False
    assert c.permit(True, "current", [], None) is True
    with pytest.raises(ValueError):
        c.target({"A7_CAMPAIGN": "only one"})
    assert c.target({}) is None
