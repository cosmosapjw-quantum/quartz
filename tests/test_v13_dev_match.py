import pytest
from tools.v13.dev_matching import thin
from tools.v13.dev_common_audit import subset


def test_midpoint_order_and_quota():
    assert thin(list(range(4)), 4) == list(range(4))
    z = thin(list(range(348)), 37)
    assert sorted(set(z)) == z and len(z) == 37 and 0 < z[0] < z[-1] < 347
    with pytest.raises(ValueError):
        thin([1], 2)


def test_common_holdout_multiplicity():
    assert subset([1, 2], [1, 2, 2])
    assert not subset([1, 1], [1, 2])
