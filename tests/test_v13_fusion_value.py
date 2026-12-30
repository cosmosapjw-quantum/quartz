from tools.v13.fusion_value import Gain, transform
from tools.v13.fusion_queries import canonical
import numpy as np


def test_orbits():
    assert len({tuple(transform([0, 4, 3], k)) for k in range(8)}) == 8
    for k in range(8):
        assert canonical(transform([1, 2, 8], k)) == canonical([1, 2, 8])


def test_product_and_counterexample():
    bank = Gain()
    x = np.zeros(8, dtype=int)
    p = bank.quote(x, np.full(28, 0.7))
    assert p["neural_value"] == 0
    bank.release(x, True, -2)
    assert bank.quote(x, np.full(28, 0.7))["neural_value"] < 0
    assert bank.quote(x, np.full(28, 0.7))["neural_flip"] > 0
