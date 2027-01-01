import pytest
from tools.v13 import future_search as s


def test_horizons():
    for n in (16, 48):
        a = {"sims_total": n, "chosen_idx": 2}
        b = {"sims_total": 16 if n == 16 else 160, "chosen_idx": 2}
        s.check_tree(
            {
                "prefix": None if n == 16 else dict(a, seed=40),
                "actual": b,
                "ticket": None if n == 16 else {"buy": True},
            },
            a,
            b,
            40,
        )
        with pytest.raises(ValueError):
            s.check_tree(
                {"prefix": dict(a, seed=11), "actual": b, "ticket": {"buy": True}},
                a,
                b,
                40,
            )


def test_queue():
    assert s.deadline(0, 8_000_000)
    assert not s.deadline(0, 8_000_001)
    assert not s.deadline(3, 20_000_001)
    with pytest.raises(ValueError):
        s.deadline(3, 1)
