"""Held-out tactical regressions, independent of the model and release assets."""

from fractions import Fraction
import pytest

from tools.v13 import a3_exact as x

DRAW = "213444413312314324301255105005622666005566"
WIN = "0601564341446111545564662220000122233"


def test_pinned_evidence():
    x.check_cases()
    assert len(x.FIXTURES) == 5
    assert sum(len(row[-1]) for row in x.FIXTURES.values()) == 6


@pytest.mark.parametrize("history", x.FIXTURES)
def test_refutation_never_awards_a_nonloss(history):
    *_, a, b, _, _ = x.FIXTURES[history]
    values = x.checked(history)
    assert set(values.values()) == {-1}
    depth = x.bounds(history, 4)
    assert depth[a] == (-1, -1)
    assert depth[b] == (-1, 1)
    assert values[b] - values[a] == 0
    assert x.checked("".join(str(6 - int(c)) for c in history)) == {
        6 - i: value for i, value in values.items()
    }


def test_positive_and_draw_controls():
    assert len(x.SEGMENTS) == 69
    assert x.checked(DRAW[:-1]) == {6: 0}
    assert x.checked(DRAW[:-3]) == {5: 0, 6: -1}
    assert x.checked(WIN[:-1])[int(WIN[-1])] == 1
    assert x.bounds(WIN[:-1], 1)[int(WIN[-1])] == (1, 1)
    assert x.bounds(DRAW[:-1], 1)[6] == (0, 0)


@pytest.mark.parametrize("bad", ["7", "0000000", "0101010", DRAW, WIN, ""])
def test_illegal_or_terminal_or_non_endgame(bad):
    with pytest.raises(ValueError):
        x.checked(bad)


def test_fail_closed():
    v = {1: -1, 3: -1}
    assert x.guard(1, 3, v, [[1, -1, -1], [3, -1, 1]]) == 3
    assert x.guard(1, 3, v, [[1, -1, -1], [3, 0, 1]]) == 1
    assert x.guard(1, 3, v, [[1, -1, -1]]) == 1
    assert x.guard(1, 3, v, [[1, -1, -1], [3, -1, 1], [3, -1, 1]]) == 1
    assert x.guard(1, 3, {1: 0, 3: -1}, [[1, -1, 1], [3, -1, 1]]) == 1
    assert x.guard(1, 3, {1: 0, 3: 1}, [[1, 0, 0], [3, 1, 1]]) == 3


def test_transport_strict_gain_control():
    p, q, gain = x.policies(((5, 0.25), (6, 0.75)), [[5, 0, 0], [6, -1, -1]])
    assert p[6] == gain == Fraction(3, 4) and q[5] == 1 and q[6] == 0
