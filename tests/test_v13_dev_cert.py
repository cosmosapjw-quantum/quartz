import math
import pytest
from tools.v13 import dev_cert as c


def test_only_singleton_is_invented_without_visit_mass():
    v = [[1, 0.25], [2, 0.75]]
    assert c.project([1, 2, 3, 4], [3, 4], v) == ("mask", [])
    assert c.project([1, 2, 3], [3], v) == ("single", [[3, 1.0]])
    assert c.project([1, 2], [], v) == ("mask", [])
    assert c.project([1, 2, 3], [2, 3], v) == ("renormalized", [[2, 1.0]])
    assert c.project([1, 2, 3], [1, 2], v) == ("renormalized", v)


@pytest.mark.parametrize(
    "safe,visits",
    [
        ([4], [[2, 1.0]]),
        ([1, 1], [[2, 1.0]]),
        ([1], [[2, 0.5], [2, 0.5]]),
        ([1], [[4, 1.0]]),
        ([1], [[2, math.nan]]),
        ([1], [[1, -1.0], [2, 2.0]]),
        ([2], []),
        ([1], [[1, 0.0]]),
        ([1], [[1, 0.5]]),
    ],
)
def test_reject_bad_certificate(safe, visits):
    with pytest.raises(ValueError):
        c.project([1, 2, 3], safe, visits)


def test_no_wrap_and_omok_overline():
    assert not c.wins({11, 12, 13, 14}, 15, -1)
    assert c.wins({0, 16, 32, 48}, 64, 1)
    assert c.wins({4, 18, 32, 46}, 60, 1)
    assert c.wins({30, 31, 33, 34}, 32, 1)
    assert not c.wins({30, 31, 33, 34, 35}, 32, 1)
    assert c.wins({30, 31, 33, 34, 35}, 32, -1)


def test_prefix_and_membership_rejected():
    with pytest.raises(ValueError):
        c.exhaustive(lambda h: {}, [1, 1], 1, [2])
    with pytest.raises(ValueError):
        c.exhaustive(lambda h: {}, [], -1, [2])
    with pytest.raises(ValueError):
        c.exhaustive(lambda h: dict(player=1, legal=[1, 2], finished=False), [], 1, [1])
