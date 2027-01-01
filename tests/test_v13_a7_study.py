import pytest
from tools.v13 import a7_study as m


def test_equal_work():
    x = {
        "M": {"clone": [1, 2, 3, 4, 5], "sf": [6, 7]},
        "S": {"clone": [8, 9, 10, 11], "sf": []},
    }
    z = m.match(x)
    assert len(z["M"]) == len(z["S"]) == 4
    assert any(t > 5 for t in z["M"]) and min(z["S"]) == 8
    x["M"]["sf"] = []
    with pytest.raises(Exception, match="opponent"):
        m.match(x)


def test_sign():
    z = m.sign([0.4, -0.1, 0.2, -0.9])
    assert z["correct"] == 4 and z["ordered"] == 2
    assert z["mse"] == pytest.approx((0.36 + 0.81 + 0.64 + 0.01) / 4)
    with pytest.raises(Exception):
        m.sign([1])
    with pytest.raises(Exception):
        m.sign([0, float("nan")])
