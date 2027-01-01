from tools.v13 import paid_product as p
import pytest


def test_product():
    row = dict(
        moves=[],
        legal=[0, 1],
        short=dict(
            sims_total=48,
            chosen_idx=0,
            root_value=0.2,
            visit_probs=[[0, 0.6], [1, 0.4]],
        ),
    )
    for mode in p.COMBINED:
        seen = []
        tickets = p.product(
            mode, p.c.calibration(), [row] * 18, lambda i: seen.append(i) or 1
        )
        assert [i for i, t in enumerate(tickets) if t["buy"]] == seen and len(seen) == 9
        for i, t in enumerate(tickets):
            assert 0 <= t["score"] <= 0.96
            assert t["observed"] == (
                0 if mode == "fixed" else sum(2 * (k // 2 + 2) <= i for k in seen)
            )
        for bad in (dict(row, gain=1), dict(row, short=dict(row["short"], value=1))):
            with pytest.raises(ValueError):
                p.product(mode, p.c.calibration(), [bad] * 4, lambda i: 0)


def test_disjoint():
    assert p.select([False, True, True, False, True]) == {1, 2}
    assert p.select([True, False, True, True, False, True]) == {0, 2, 3, 5}
