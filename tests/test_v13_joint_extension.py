from tools.v13.joint_extension import propose
import pytest


def test_veto_is_conservative():
    args = (1, [0, 1, 2], [[2, 0.3], [1, 0.5], [0, 0.2]])
    assert propose(*args, lambda k: k == 1) == (2, [1, 2])
    assert propose(*args, lambda k: k == 2) == (1, [1])
    assert propose(*args, lambda k: True) == (1, [1, 2, 0])
    assert propose(1, [0, 1, 2], [[1, 1.0]], lambda k: k == 1) == (0, [1, 0])
    with pytest.raises(ValueError):
        propose(0, [0, 1], [[2, 1.0]], lambda k: True)
