import pytest
from tools.v13.deep_transfer import score, stats


def test_bad_sign_or_move():
    with pytest.raises(ValueError):
        score({"legal": [0, 1], "values": [2, 0]}, 1)
    with pytest.raises(ValueError):
        score({"legal": [0, 1], "values": [1, -1]}, 3)
    assert score({"legal": [0, 1], "values": [1, -1]}, 1) == 2


def test_cost_selection():
    a = {
        "short": {"blocks": 2, "sims_total": 32},
        "long": {"blocks": 10, "sims_total": 160},
    }
    assert stats(a)
    a["long"]["sims_total"] = 159
    assert not stats(a)
