import numpy as np
import pytest
from tools.v13 import deep_tree as t


def short(i):
    return dict(
        moves=[0, 1],
        legal=[2, 3],
        short=dict(
            sims_total=32,
            blocks=2,
            gpu_blocks=1,
            root_value=0.0,
            chosen_idx=2,
            visit_probs=[[2, 0.5 + i], [3, 0.5 - i]],
        ),
    )


def test_ledger_sims_and_drift():
    a = short(0.125)["short"]
    b = dict(a, blocks=10, sims_total=160)
    assert t.same(a, a)
    assert t.same(b, b)
    assert not t.same(a, b)
    assert not t.same(a, dict(a, chosen_idx=3))
    assert not t.same(b, dict(b, root_value=1.0))
    assert not t.same(a, dict(a, gpu_blocks=2))
    assert not t.same(a, dict(a, visit_probs=[[2, 1.0]]))


def test_online_updates_and_ties():
    c = t.Online("neural_value", [], np.full((256, 28), 0.125))
    s = [short(0.0), short(0.1)]
    for n in (0, 0, 1, 2, 3):
        ticket = c.decide(s)
        assert ticket["j"] == 0 and c.bank.n == n
        c.publish(ticket, s, [s[0]["short"], s[1]["short"]])
    assert all(not y for _, y in c.waiting)
    with pytest.raises(ValueError):
        c.decide([{**r, "long": {}} for r in s])


def test_stopped_tree_cannot_change():
    c = t.Online("margin", [], np.full((256, 28), 0.25))
    s = [short(0.1), short(0.0)]
    ticket = c.decide(s)
    assert ticket["j"] == 1
    with pytest.raises(ValueError):
        c.publish(ticket, s, [dict(s[0]["short"], chosen_idx=3), s[1]["short"]])
