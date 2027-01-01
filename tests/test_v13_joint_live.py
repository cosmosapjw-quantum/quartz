from tools.v13.joint_live import sequence, bill
import pytest


def test_same_offsets():
    assert sequence(1, 1) == sequence(0, 0) == ("proof4", "veto4")
    assert sequence(0, 1) == sequence(1, 0) == ("veto4", "proof4")


def test_price_after_response():
    assert bill(0, 0, 7_900_000, 8_000_000, 0) == (True, True)
    assert bill(1, 4_000_000, 8_001_000, 12_000_001, 1) == (False, True)
    with pytest.raises(ValueError):
        bill(0, 10, 500, 470, 0)


def test_incomplete_rejection():
    from tools.v13.joint_live_audit import resolve

    r = dict(
        mode="veto4",
        proof=dict(bounds=[[0, -1, 1], [1, -1, 1]]),
        call=dict(response=dict(chosen_idx=1, visit_probs=[[0, 0.3], [1, 0.7]])),
        first=1,
        probes=[[1, 3, [[2, 1, 1]]]],
    )
    with pytest.raises(ValueError):
        resolve(r, [0, 1])
    r["probes"].append([0, 3, [[2, -1, 1]]])
    assert resolve(r, [0, 1]) == 0
