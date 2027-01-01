import pytest
from tools.v13 import joint_follow as f, joint_wall as w


def test_shared():
    x = dict(i=1, seed=12, legal=[3, 7])
    rows = [
        dict(i=1, seed=12, arm=k, phase=h, action=(7 if h else 3))
        for k in w.ARMS
        for h in (0, 1)
    ]
    assert f.unique(x, rows) == [3, 7]
    with pytest.raises(ValueError):
        f.unique(x, rows[1:] + rows[1:2])
    with pytest.raises(ValueError):
        f.unique(x, rows + [rows[0]])
    rows[2]["action"] = 11
    with pytest.raises(ValueError):
        f.unique(x, rows)
