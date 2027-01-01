"""Deterministic algebra checks independent of model code."""

from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path


def check():
    count = 0
    for g, h in product(range(-40, 41), repeat=2):
        assert 0 <= max(g, 0) - int(h > 0) * g <= abs(g - h)
        count += 1
    payoff = signed = 0
    for theta, a, b in product([-1, 1], range(3), range(3)):
        payoff += F(9, 18) * (a == 0 and b == 1 and theta > 0) * theta
        signed += F(9, 18) * (a == 0 and b == 1) * theta
    assert payoff == F(1, 2) and signed == 0
    # C and CR have same trace but variances (1,0) and (0,1).
    diag = lambda x: [sum(a * a for a in col) / len(x) for col in zip(*x)]
    x, y = [(1, 0), (-1, 0)], [(0, 1), (0, -1)]
    assert diag(x) != diag(y) and sum(diag(x)) == sum(diag(y))
    assert diag(x) == diag(x[::-1])
    return dict(
        regret_cases=count,
        ipw_delayed=float(payoff),
        always=float(signed),
        equal_trace_distinct_diagonal=[diag(x), diag(y)],
        hindsight_bias=0.5,
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
