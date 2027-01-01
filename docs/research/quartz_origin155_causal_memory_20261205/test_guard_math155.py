import math
import pytest
from guard_math155 import mask_ce_excess


def stable_ce(logits, target):
    top = max(logits)
    delta = [x - top for x in logits]
    logsum = math.log(math.fsum(math.exp(x) for x in delta))
    return math.fsum(p * (logsum - x) for p, x in zip(target, delta))


@pytest.mark.parametrize("shift", [0.0, -1e9, -1e9 - 10.0])
@pytest.mark.parametrize("mass", [0.0, 0.9, 1.0, 1.1])
@pytest.mark.parametrize("illegal", [0, 1, 7])
def test_mask_partition_identity(shift, mass, illegal):
    legal = [shift - 2.0, shift - 1.0, shift + 0.5]
    target = [mass * 0.2, mass * 0.3, mass * 0.5]
    actual = stable_ce(legal + [-1e9] * illegal, target + [0.0] * illegal) - stable_ce(
        legal, target
    )
    bound = mask_ce_excess(legal, illegal, mass)
    assert actual == pytest.approx(bound, abs=2e-14, rel=2e-14)
    assert bound >= 0


def test_sentinel_can_change_the_mathematical_objective():
    assert mask_ce_excess([-1e9 - 2.0, -1e9 - 1.0], 7, 1.0) > 2.0
    assert (
        mask_ce_excess([0.0, 1.0], 7, 1.0) == 0.0
    )  # float64 underflow, not a real-number zero claim
    with pytest.raises(ValueError):
        mask_ce_excess([], 1, 1.0)
    with pytest.raises(ValueError):
        mask_ce_excess([0.0], -1, 1.0)
    with pytest.raises(ValueError):
        mask_ce_excess([math.nan], 1, 1.0)
