import pytest
from tools.v13.future_route import decide


def test_guards():
    lost = [[3, -1, -1], [5, -1, -1]]
    assert decide(lost, False) == 3 and decide(lost, True) is None
    assert decide([[3, -1, -1], [5, -1, 1]], True) == 5
    assert decide([[3, -1, 1], [5, 1, 1]], True) == 5
    assert decide([[3, -1, 1], [5, -1, 1]], True) is None
    with pytest.raises(ValueError):
        decide([[2, 0, -1]], True)
