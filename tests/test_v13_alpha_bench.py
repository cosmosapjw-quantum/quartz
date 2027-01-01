import copy
import pytest
from tools.v13.alpha_bench import verify, summarize, replay_request


def sample():
    return dict(
        chosen_idx=2,
        gq4=dict(
            skipped=False,
            first=1,
            proof=dict(bounds=[[1, -1, 1], [2, -1, 1]]),
            probes_count=1,
            probes=[[1, 5, [[2, 1, 1]]]],
        ),
    )


def record():
    return dict(
        best=2,
        proposed=1,
        visits=[[1, 1.0]],
        skipped=False,
        cert=dict(bounds=[[1, -1, 1], [2, -1, 1]]),
        probes=[dict(a=1, table=[[2, 1, 1]])],
    )


def test_support():
    assert verify(record(), sample()) == (2, 1)
    assert replay_request([0], record())["chosen_idx"] == 1
    assert "chosen_idx" not in replay_request([0], dict(skipped=True))


@pytest.mark.parametrize(
    "field", ["first", "action", "skipped", "interval", "root", "count", "order"]
)
def test_reject(field):
    actual = copy.deepcopy(sample())
    t = actual["gq4"]
    if field == "first":
        t["first"] = 2
    if field == "action":
        actual["chosen_idx"] = 1
    if field == "skipped":
        t["skipped"] = True
    if field == "interval":
        t["probes"][0][-1][0][1] = 0
    if field == "root":
        t["proof"]["bounds"].reverse()
    if field == "count":
        t["probes_count"] = 2
    if field == "order":
        t["probes"][0][0] = 2
    with pytest.raises(ValueError):
        verify(record(), actual)


def test_tails():
    a = summarize([1, 2, 3, 4, 100])
    assert a["p99"] == 100 and a["median"] == 3 and a["sum"] == 110
    for z in [[], [0], [False], [-1], [1.5]]:
        with pytest.raises(ValueError):
            summarize(z)


@pytest.mark.parametrize("n", [1, 63, 64, 1188])
def test_arms_reversed_per_history(n):
    from tools.v13.alpha_bench import arm_order

    for i in range(n):
        assert arm_order(0, i, n) == arm_order(1, n - 1 - i, n)[::-1]
