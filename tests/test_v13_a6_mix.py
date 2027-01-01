import pytest
from tools.v13 import a6_play as a, a6_fit as m


def test_pairs():
    for mode, count in [("mix", 16), ("arena", 112)]:
        games = list(a.jobs(mode, True))
        assert len(set(games)) == len(games) == count
        for i, seat, pair, clock in games:
            assert (i, -seat, pair, clock) in games
            if clock == "wall":
                assert (i, seat, pair, "virtual") in games


def test_no_opponent_after_cutoff():
    assert a.opponent(None, False) is None
    assert all("sf" not in k for _, _, k, _ in a.jobs("mix", False))


@pytest.mark.parametrize("n", [0, 5, -1, True, 1.1])
def test_thin(n):
    with pytest.raises(ValueError):
        m.thin([0, 1, 2, 3], n)


def test_balanced():
    for n in range(1, 40):
        for k in range(1, n + 1):
            x = m.thin(list(range(n)), k)
            assert x == sorted(set(x)) and len(x) == k
