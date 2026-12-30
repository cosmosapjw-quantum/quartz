import pytest
from tools.v13.deep_tactical import summary, oracle


def test_budget_and_action_are_different_endpoints():
    xs = [
        dict(clock=c, rtt_ns=r, deadline_miss=False, chosen_idx=a)
        for c in ("wall", "virtual")
        for r, a in [(8_000_000, 1), (8_000_001, 114)]
    ]
    for v in summary(xs).values():
        assert (v["wrong"], v["rtt_over"], v["search_over"], v["p95_rtt_ns"]) == (
            1,
            1,
            0,
            8_000_001,
        )
    with pytest.raises(ValueError):
        summary(xs[:-1])


def test_fixed_defense_oracle():
    assert oracle() == dict(legal=217, safe=[114], reply_pairs=46872)
