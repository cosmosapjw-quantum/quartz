import pytest
from tools.v13 import paid_cpu as p


def test_symmetry():
    for q in (0, 0.5, 1):
        assert p.uncertainty({"root_value": -q}) == p.uncertainty({"root_value": q})
    with pytest.raises(ValueError):
        p.uncertainty({"root_value": 1.1})


def test_eligible_and_delay():
    c = p.calibration()
    row = {
        "legal": [0, 1],
        "moves": [2],
        "short": {
            "chosen_idx": 0,
            "sims_total": 48,
            "root_value": 0.0,
            "visit_probs": [[0, 0.5], [1, 0.5]],
        },
    }
    for k in p.POLICIES:
        z = p.allocate(k, c, [row] * 12, lambda i: 1)
        assert sum(r["buy"] for r in z) == 6
        assert all(not r["observed"] for r in z[:4])
        with pytest.raises(ValueError):
            p.allocate(k, c, [dict(row, lane="hex5")] * 12, lambda i: 1)


def test_no_unpurchased_peek():
    row = {
        "legal": [0, 1],
        "moves": [2],
        "short": {
            "chosen_idx": 0,
            "sims_total": 48,
            "root_value": 0.0,
            "visit_probs": [[0, 0.5], [1, 0.5]],
        },
    }
    exposed = []
    z = p.allocate(
        "rank", p.calibration(), [row] * 12, lambda i: exposed.append(i) or 1
    )
    assert exposed == [i for i, v in enumerate(z) if v["buy"]]
    changed = p.allocate("rank", p.calibration(), [row] * 12, lambda i: 0)
    assert changed[:4] == z[:4]


def test_uniform():
    r = p.reference([1, 0, 0, -1], 5)
    assert r["expect"] == 5 and r["best"] == 4 and r["worst"] == 6
    assert r["mass"] == {"4": "2", "5": "2", "6": "2"}
