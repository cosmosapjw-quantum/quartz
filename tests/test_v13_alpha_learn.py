from itertools import product
import pytest
from tools.v13 import alpha_learn as a


def test_survival():
    intervals = [(lo, h) for lo in (-1, 0, 1) for h in range(lo, 2)]
    for cells in product(intervals, repeat=3):
        b = [(i, *pair) for i, pair in enumerate(cells)]
        for p in ([1.0, 0.0, 0.0], [0.2, 0.4, 0.4]):
            q = a.condition([0, 1, 2], list(enumerate(p)), b)
            survivors = {i for i, _, hi in b if hi >= max(x[1] for x in b)}
            assert sum(dict(q).values()) == pytest.approx(1)
            assert all(w == 0 or i in survivors for i, w in q)
            if not any(p[i] for i in survivors):
                assert set(dict(q)) == survivors
            for y in product(*(range(lo, hi + 1) for lo, hi in cells)):
                assert all(i in survivors for i, v in enumerate(y) if v == max(y))


def test_mass():
    p = [[2, 0.2], [0, 0.3], [1, 0.5]]
    q = a.condition([0, 1, 2], p, [(0, 0, 0), (1, -1, -1), (2, -1, 0)])
    assert dict(q) == pytest.approx({0: 0.6, 2: 0.4})
    assert p == [[2, 0.2], [0, 0.3], [1, 0.5]]
    assert a.condition([0, 1], [[0, 1.0]], [(0, -1, -1), (1, -1, -1)]) == [[0, 1.0]]


@pytest.mark.parametrize(
    "p,b",
    [
        ([[0, 1.0]], [(0, 0, 0)]),
        ([[0, 1.0]], [(1, 0, 0), (1, 1, 1)]),
        ([[0, 1.0]], [(0, 0, -1), (1, 1, 1)]),
        ([[0, 1.0]], [(0, False, 0), (1, 1, 1)]),
        ([[2, 1.0]], [(0, 0, 0), (1, 1, 1)]),
        ([[1, float("nan")]], [(0, 0, 0), (1, 1, 1)]),
        ([[1, 0.5], [1, 0.5]], [(0, 0, 0), (1, 1, 1)]),
    ],
)
def test_bad_target(p, b):
    with pytest.raises(ValueError):
        a.condition([0, 1], p, b)


def test_signed_draw_and_independent_change():
    from tools.v13.alpha_learn_audit import reconstruct

    row = dict(
        terminal_z=-0.0, visit_probs=[[0, 0.75], [1, 0.25]], player=-1, legal=[0, 1]
    )
    value = dict(z=-0.0, target=-0.0, player=-1, i=0, bounds=[[0, -1, -1], [1, 0, 0]])
    cert = dict(
        values={"othello6": [value]},
        defenses=[],
        records=[dict(lane="othello6", i=0, target=[[1, 1.0]])],
    )
    want = a.fingerprint({"othello6": [[-0.0], [[0.0, 1.0]]]})
    assert reconstruct({"othello6": [row]}, "PR", cert) == want
    cert["records"][0]["target"] = [[0, 1.0]]
    with pytest.raises(ValueError):
        reconstruct({"othello6": [row]}, "PR", cert)
