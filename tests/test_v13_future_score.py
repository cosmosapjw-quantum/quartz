from tools.v13 import future_score as f
import pytest


def test_queue_debt():
    assert f.account(10, 4, 13, 0, 4, 8) == (6, 3, 9, 0)
    assert f.account(17, 12, 20, 2, 4, 8) == (5, 3, 8, 1)
    with pytest.raises(ValueError):
        f.account(8, 8, 13, 11, 4, 8)


def test_paired():
    assert f.pair_stat([0, 0.5, -0.5, 0.5]) == {
        "plus": 2,
        "minus": 1,
        "ties": 1,
        "score_gain": 0.5,
    }
    with pytest.raises(ValueError):
        f.pair_stat([float("nan")])


def test_separate_denominators():
    ref = {
        "all": {
            "rows": 4,
            "score": 2,
            "lost": 1,
            "lost_score": 0,
            "lost_rows": 0,
            "n": 4,
        },
        "preserve": {
            "rows": 8,
            "score": 2,
            "lost": 1,
            "lost_score": 0,
            "lost_rows": 4,
            "n": 4,
        },
        "native": {
            "rows": 12,
            "score": 1,
            "lost": 1,
            "lost_score": 0,
            "lost_rows": 4,
            "n": 4,
        },
    }
    z = f.sensitivity(ref)
    assert (
        z["n"] == 3
        and z["saved_on_subset"] == 0.5
        and z["saved_with_preservation"] == 1 / 3
    )
    ref["preserve"]["lost_rows"] = 0
    with pytest.raises(ValueError):
        f.sensitivity(ref)
