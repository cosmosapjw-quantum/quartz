from itertools import combinations
import numpy as np
import pytest
from tools.v13 import paid_independent as d


def test_forecast():
    a = np.array([-1.0, 0.0, 1.0, 2.0])
    from itertools import product

    for t in range(1, 5):
        exact = np.mean([sorted(v) for v in product(a, repeat=t)], axis=0)
        assert np.allclose(d.quantiles(a, t), exact)


def test_supplement():
    w = [1, -2, 0, 2, 1, 0]
    values = [sum(x) for x in combinations(w, 3)]
    a, b = d.supplement(w)
    assert a == pytest.approx(np.mean(values))
    assert b == pytest.approx(np.var(values))
    with pytest.raises(ValueError):
        d.supplement([1, 2, 3])


def test_clock_and_folds():
    assert [d.release(i) for i in range(6)] == [4, 4, 6, 6, 8, 8]
    assert d.split("othello")[1] == ["othello6", "othello8"]
    assert d.solve((1, 1, 1, -1, -1, 0, 0, 0, 0)) == -1


def test_lag_replay_detects_early_and_spurious_feedback():
    # Constant zero score fixes the tie rule and purchases every other opportunity.
    bank = dict(utility=np.zeros(112), feedback=np.full(112, 0.5))
    old = (bank, d.dp(np.zeros(2), True))
    log = []
    for i in range(96):
        offer = dict(
            visit_probs=[[0, 1.0]], root_value=0.0, chosen_idx=0, sims_total=32
        )
        ticket = dict(
            i=i,
            b=48 - (i + 1) // 2,
            n=max(0, (i - 2) // 2),
            raw=0.0,
            score=0.0,
            buy=i % 2 == 0,
        )
        log.append(
            (
                dict(legal=[0, 1], moves=[]),
                dict(
                    offer=offer,
                    ticket=ticket,
                    buy=ticket["buy"],
                    actual={"chosen_idx": 1},
                ),
            )
        )
    assert d.replay("legacy", {}, old, log)[1] == 46
    log[3][1]["ticket"]["n"] = 1
    with pytest.raises(ValueError, match="lag state"):
        d.replay("legacy", {}, old, log)
    log[3][1]["ticket"]["n"] = 0
    log[4][1]["ticket"]["buy"] = False
    with pytest.raises(ValueError, match="allocation"):
        d.replay("legacy", {}, old, log)
