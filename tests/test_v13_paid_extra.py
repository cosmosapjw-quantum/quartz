import numpy as np
import pytest
from tools.v13 import paid_extra as e


class Shadow:
    def __init__(self):
        self.i = 0
        self.log = []

    def decide(self, row):
        buy = self.i % 2 == 0
        self.i += 1
        return dict(buy=buy)

    def publish(self, chosen):
        self.log.append(chosen)


def test_rejected_only_and_no_feedback():
    s = Shadow()
    a = e.Supplement(s, 5301000)
    bought = []
    for i in range(96):
        t = a.decide({})
        bought.append(t["buy"])
        a.publish(t, i)
    assert bought[::2] == [True] * 48
    assert sum(bought) == 72 and a.remaining == a.extra == 0
    assert s.log == [i if i % 2 == 0 else None for i in range(96)]
    assert bought[1::2] == list(e.draws(5301000))


def test_fixed_seed_replay():
    for seed in range(5301000, 5301005):
        rng = np.random.default_rng(seed)
        choices = []
        for n in range(48, 0, -1):
            choices.append(bool(rng.integers(n) < 24 - sum(choices)))
        assert list(e.draws(seed)) == choices and sum(choices) == 24


def test_exhaustion():
    s = Shadow()
    s.i = 1
    a = e.Supplement(s, 5301000)
    a.remaining = 0
    with pytest.raises(ValueError):
        a.decide({})
