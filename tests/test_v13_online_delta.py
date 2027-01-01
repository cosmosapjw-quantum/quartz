from itertools import product

import pytest
from tools.v13.online_delta import credit


def test_one_arm():
    for x, y, z, w, u in product(
        range(-1, 2), range(-1, 2), range(-1, 2), range(-1, 2), (0, 1)
    ):
        values = {0: x, 1: y, 2: z, 3: w}
        assert credit(1, u, 0, 1, values.__getitem__) + credit(
            0, u, 2, 3, values.__getitem__
        ) == (2 * u - 1) * (y - x - w + z)
        assert credit(1, u, 33, 33, values.__getitem__) == 0
    with pytest.raises(ValueError):
        credit(1, 1, 0, 1, {0: -1, 1: 2}.__getitem__)
