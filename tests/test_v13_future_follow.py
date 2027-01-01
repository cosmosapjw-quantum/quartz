import pytest
from tools.v13 import future_follow as f


def test_union():
    row = {
        "end": {"3": {"actual": {"chosen_idx": 1}}, "10": {"actual": {"chosen_idx": 2}}}
    }
    z = [{"response": {"chosen_idx": 3}}, {"response": {"chosen_idx": 2}}]
    assert f.actions(row, z, None, [1, 2, 3]) == [1, 2, 3]
    with pytest.raises(ValueError):
        f.actions(row, z, 4, [1, 2, 3])


def test_score():
    assert f.score(-1, -1) == 1
    assert f.score(-1, 1) == 0
    assert f.score(1, 0) == 0.5
    with pytest.raises(ValueError):
        f.score(2, 1)
