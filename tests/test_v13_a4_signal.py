"""Public reproducibility and mutation tests of the nine matched fits."""

from fractions import Fraction
import pytest
from tools.v13 import a4_signal as s


def test_public_replay():
    assert s.build() == s.read(s.DOC / "SIGNAL.json")


@pytest.mark.parametrize(
    ("visits", "diff", "cc"),
    [([[0, 1]], 0, 2), ([[0, 0.5], [1, 0.5]], Fraction(1, 2), 1), ([[1, 1]], 0, 0)],
)
def test_fixed_logit_contrast(visits, diff, cc):
    r = dict(
        visits=visits, bounds=[[0, -1, -1], [1, 1, 1], [2, 1, 1]], distinct=bool(diff)
    )
    assert s.contrast(r) == (diff, cc)


@pytest.mark.parametrize(
    "field", ["steps", "initial", "order", "loss_hash", "verified_reload"]
)
def test_reject_unpaired(field):
    m = s.read(s.DOC / "MODEL.json")
    m["fits"][0][field] = None
    with pytest.raises(ValueError, match="pairing"):
        s.paired(m)


@pytest.mark.parametrize(
    "field", ["gid", "strict", "action", "regret", "sqerr", "orbit"]
)
def test_probe_mutations(field):
    refs = {
        (r["lane"], r["orbit"]): r
        for r in s.read(s.DOC / "rows.json")
        if r["role"] == "eval"
    }
    probe = s.read(s.DOC / "MODEL.json")["fits"][0]["challenge"]
    probe["points"][0][field] = None
    with pytest.raises(ValueError, match="evaluation"):
        s.probe(probe, refs)


def test_double_count_othello():
    exact = s.read(s.DOC / "MODEL.json")["fits"][0]["exact"]
    exact["macro"]["regret"] = s.mean(
        r["regret"] / r["n"] for r in exact["lanes"].values()
    )
    with pytest.raises(ValueError, match="macro"):
        s.exact(exact)


def test_gomoku_forced_loss_is_zero_regret():
    from tools.v13 import a3_confirm as g

    # Public replay of the first retained Gomoku7 panel entry, global index 1024.
    moves = [
        10,
        12,
        40,
        28,
        21,
        32,
        31,
        1,
        25,
        26,
        22,
        45,
        19,
        47,
        46,
        27,
        2,
        42,
        17,
        33,
        7,
        15,
        9,
        43,
        44,
        11,
        5,
        0,
        48,
        3,
        6,
        14,
        35,
        16,
        36,
        34,
        23,
        41,
        39,
        18,
        20,
    ]
    board, who = g.recover("gomoku7", moves)
    assert len(moves) == 41 and 3 - 2 * who == (-1) ** len(moves) == -1
    values = g.table("gomoku7", board, who)
    assert values == dict.fromkeys([4, 8, 13, 24, 29, 30, 37, 38], -1)
    assert all(max(values.values()) - q == 0 for q in values.values())
