import pytest
from tools.v13 import future_mid as m


def test_fixed():
    assert m.depth("othello6") == 16
    assert m.depth("gomoku7") == 24
    with pytest.raises(ValueError):
        m.depth("bad")
    assert len({m.seed(k, i) for k in m.LANES for i in range(96)}) == 480
    with pytest.raises(ValueError):
        m.seed("hex5", 96)


def test_queue():
    for w in range(10):
        for s in range(10):
            for t in range(10):
                assert m.wait(m.wait(w, s, 4), t, 4) == max(0, t - 4, w + s + t - 8)
    with pytest.raises(ValueError):
        m.wait(0, -1, 4)
