import pytest
from tools.v13 import online_wall_audit as w


def test_quota():
    for mode in w.a.MODES:
        if mode == "native":
            continue
        state = w.Pair(mode)
        first = False
        for i, q in enumerate((0.0, 1.0, 1.0, 0.0, 1.0, 1.0)):
            decision = w.accept(mode, q, i) if i % 2 == 0 else not first
            if i % 2 == 0:
                first = decision
            state.verify([i, i, q, decision, 10], i, 144 if decision else 48)
            state.verify(None, 0, 16)
        assert state.i == 6
        assert state.bought == 3


def test_corrupt():
    for bad, n in (
        ([0, 0, 0.0, False, 2], 48),
        ([0, 0, 0.0, True, 2], 161),
        ([0, 1, 0.0, True, 2], 125),
        ([0, 0, 1.0, False, 2], 50),
        ([0, 0, 1.05, False, 2], 48),
        ([1, 0, 0.0, True, 2], 112),
        (None, 49),
    ):
        with pytest.raises(ValueError):
            w.Pair("U").verify(bad, 0, n)
    with pytest.raises(ValueError):
        w.Pair("native").verify([0, 0, 0.0, True, 2], 0, 50)


def test_counterexamples():
    assert w.accept("U", 0, 99)
    assert not w.accept("U", 1, 99)
    assert not w.accept("U", -1, 99)
    assert w.accept("first", 1, 99)
    assert w.accept("coin", 1, 0)
    assert not w.accept("coin", 0, 2)


def test_gap_and_second():
    st = w.Pair("U")
    st.verify([12, 0, 0.0, True, 5], 12, 48)
    st.verify(None, 13, 48)
    with pytest.raises(ValueError):
        st.verify([14, 1, 0.0, True, 5], 14, 100)
    st.verify([14, 1, 0.0, False, 5], 14, 48)
    assert (st.i, st.bought) == (2, 1)
    w.Pair("Uwall").verify([99, 0, 0.0, True, 5], 99, 870)


def test_asymmetric_prefix_costs():
    def event(q, x, y, z):
        return dict(q=q, counts=dict(regret=x, bought=y, sims=z))

    rows = {
        "coin": [event(0.5, 2, 0, 48), event(0.1, 1, 1, 120), event(None, 0, 0, 16)],
        "U": [event(0.5, 0, 1, 160), event(0.2, 2, 0, 48), event(0.1, 2, 0, 48)],
    }
    t = w.compare(rows, "coin", "U")
    assert (
        t["gain"],
        t["same_q_gain"],
        t["same_q_delta_sims"],
        t["same_q_grant_changed"],
    ) == (-1, 2, 112, 1)
    assert t["eligibility_mismatch"] == t["score_mismatch"] == 1


def test_counterfactual():
    t = w.decomposition(
        [
            (1, 2, 0, True),
            (0, 1, 2, True),
            (0, 1, 0, False),
            (1, 2, 2, True),
            (1, 1, 0, True),
        ]
    )
    assert t["all"]["gain"] == 1 and t["all"]["pairs"] == 2
    assert t["aligned"]["gain"] == 1.5 and t["aligned"]["pairs"] == 1


def test_empirical_envelope():
    t = {
        k: dict(rtt_ns={"total": i * 1000000}, regret=y)
        for i, (k, y) in enumerate((("U", 8), ("Uwall", 3), ("native", 0)), 1)
    }
    out = w.envelope(t)
    assert (
        out["linear_gain"] == 1
        and out["low"] == 3
        and out["high"] == 5
        and out["strict_window"]
    )
    t["Uwall"]["regret"] = 4
    assert not w.envelope(t)["strict_window"]
