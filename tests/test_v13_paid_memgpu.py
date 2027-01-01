from copy import deepcopy
import pytest
from tools.v13 import paid_memgpu_audit as a


def test_meter():
    w = dict(
        variant="native",
        uniform_rows=0,
        real_rows=5,
        offered=5,
        requests=[2, 3],
        slots=24,
        graphs=[[2, 12], [3, 12]],
    )
    a.meter(w)
    for k in ["real_rows", "offered", "slots", "uniform_rows"]:
        bad = deepcopy(w)
        bad[k] += 1
        with pytest.raises(ValueError):
            a.meter(bad)


def test_crossover():
    rows = [
        dict(
            slot=i,
            server=s,
            version=1 - s,
            model="m",
            lane="l",
            phase=0,
            j=1,
            arm="a",
            clock="wall",
        )
        for i, s in enumerate((0, 1, 1, 0))
    ]
    a.check_group(rows)
    for k, v in [("phase", 1), ("slot", 3), ("server", 0), ("version", 1)]:
        bad = deepcopy(rows)
        bad[1][k] = v
        with pytest.raises(ValueError):
            a.check_group(bad)


def test_disagreement_controls():
    def group(order):
        return [
            dict(version=v, response=dict(chosen_idx=a))
            for v, a in zip([1, 0, 0, 1], order, strict=True)
        ]

    positive = a.disagreement(group([1, 2, 2, 1]))
    assert positive["cross"] == 4 and positive["excess"] == 1
    noisy = a.disagreement(group([1, 2, 1, 2]))
    assert noisy["cross"] == 2 and noisy["within"] == [1, 1] and noisy["excess"] == -0.5
