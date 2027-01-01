import pytest
from tools.v13.jan_drop import tags


def sample():
    return [
        dict(reply={}),
        dict(
            reply=dict(
                wall_ms=5.0,
                request_wall_ms=6.0,
                jan_engine_ns=333,
                jan_engine_eval_ns=400,
            )
        ),
    ]


def test_valid_pair():
    assert tags(sample()) == (333, 400)


@pytest.mark.parametrize(
    "key,value",
    [
        ("jan_engine_ns", 500),
        ("jan_engine_ns", -1),
        ("jan_engine_eval_ns", 1_000_001),
        ("jan_engine_ns", False),
        ("jan_engine_eval_ns", None),
    ],
)
def test_invalid_tag(key, value):
    x = sample()
    x[1]["reply"][key] = value
    with pytest.raises(ValueError):
        tags(x)


def test_scope():
    x = sample()
    x[0]["reply"]["jan_engine_ns"] = 0
    with pytest.raises(ValueError):
        tags(x)
    x = sample()
    x[1]["reply"].pop("jan_engine_ns")
    with pytest.raises(ValueError):
        tags(x)


def test_missing_or_duplicated_pairs():
    from tools.v13.jan_drop_audit import sequence

    xs = [
        dict(slot=s, clock=c, rep=i, idx=j, first=(s + i + j) % 2)
        for s in range(2)
        for c in ("virtual", "wall")
        for i in range(2)
        for j in range(3)
    ]
    sequence(xs, 3)
    for bad in (xs[:-1], xs + xs[:1], xs[1:] + xs[:1]):
        with pytest.raises(ValueError):
            sequence(bad, 3)
    xs[0]["first"] = 1
    with pytest.raises(ValueError):
        sequence(xs, 3)


def test_reject_silent_move_drift():
    from tools.v13.jan_drop_audit import semantic

    pair = sample()
    for x in pair:
        x["reply"].update(sims_total=160, chosen_idx=1)
    semantic(pair)
    pair[0]["reply"]["chosen_idx"] = 2
    with pytest.raises(ValueError):
        semantic(pair)


def test_no_double_count():
    from tools.v13.jan_drop_audit import wall

    pair = sample()
    pair[1]["reply"].update(
        budget_us=8000, budget_reserve_us=1250, search_budget_us=6750
    )
    stats = wall([dict(pair=pair)])
    assert stats["engine_share_lower"] == 333 / 1_000_000
    assert stats["other_upper_ns"]["total"] == 1_000_000 - 333
    pair[1]["reply"]["search_budget_us"] = 5700
    with pytest.raises(ValueError):
        wall([dict(pair=pair)])
