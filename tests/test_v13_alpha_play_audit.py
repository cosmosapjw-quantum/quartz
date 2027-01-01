import pytest
from tools.v13 import alpha_play_audit as a


def test_rtt_and_misses():
    row = {
        "e2e_ns": 8_000_000,
        "rtt_ns": 7_990_000,
        "ser_ns": 4000,
        "parse_ns": 6000,
        "t_recv_mono_ns": 8_990_000,
        "t_send_mono_ns": 1_000_000,
    }
    assert a.elapsed(row) == 8_000_000
    assert a.clock([8000000, 8000001])["late"] == 1
    assert a.clock([8000000, 8000001])["p99_ms"] == 8.000001
    with pytest.raises(ValueError):
        a.elapsed(dict(row, parse_ns=0))


def test_censor():
    z = [
        {"result": v, "lane": lane}
        for lane, v in [("othello6", "W"), ("othello8", "L"), ("gomoku7", "C")]
    ]
    assert a.value(z) == [0.25, 0.75]
    assert a.diff([0, 0.25], [0.5, 0.75]) == [-0.75, -0.25]


def test_paired_censoring():
    from tools.v13.alpha_play_compare import contrast
    from tools.v13.alpha_play_plan import SEEDS
    from itertools import product

    table = {}
    for k, j, s, seat in product(
        ("othello6", "othello8", "hex5"), range(3), SEEDS, (1, -1)
    ):
        table[k, j, s, seat, "PR", "proof"] = "C" if k == "hex5" else "W"
        table[k, j, s, seat, "OO", "proof"] = "D"
    z = contrast(
        table, ("othello6", "othello8", "hex5"), ("PR", "proof"), ("OO", "proof")
    )
    assert z["point"] == z["sensitivity"] == [0, 0.5]
    assert z["pairs"] == {"positive": 18, "censored": 9}


def test_gate_in_unavailable_lane():
    with pytest.raises(ValueError, match="unsupported"):
        a.ruling(None, "chess", [], {"gq4": {}}, "raw")


def test_empty_ledger():
    assert a.clock([]) == dict(n=0, late=0, p99_ms=None, mean_ms=None)
    with pytest.raises(ValueError):
        a.value([])


def test_uncertainty_preserves_censors():
    assert a.value([dict(lane="hex5", result="C")]) == [0.0, 1.0]
    with pytest.raises(ValueError):
        a.value([dict(lane="hex5", result="unknown")])
