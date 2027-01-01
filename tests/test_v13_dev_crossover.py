import pytest
from tools.v13.dev_crossover import summary


def schedule():
    old, rows = [], []
    for i in range(144):
        x = dict(
            model="m",
            lane="l",
            arm="a",
            j=i,
            request=dict(j=i),
            response=dict(wall_ms=4.0, request_wall_ms=5.0),
        )
        old.extend(
            [dict(x, rtt_ns=8000001 if i < 35 else 8000000), dict(x, rtt_ns=7000000)]
        )
        for k in range(4):
            for s in (0, 1, 1, 0):
                v = ("before", "after")[s ^ (k // 2)]
                rows.append(
                    dict(
                        x,
                        version=v,
                        server=s,
                        traced=s == k % 2,
                        rtt_ns=8000000 + (v == "after"),
                    )
                )
    return old, rows


def test_fixed_crossover():
    old, rows = schedule()
    r = summary(rows, old)
    assert r["historical_late_keys"] == 35
    assert r["cells"]["after_off"]["late"] == 576
    assert r["cells"]["after_on"]["earlier_late_keys_overruns"] == 140
    assert r["cells"]["before_on"]["late"] == 0
    assert r["paired_after_minus_before_ns"]["median"] == 1


@pytest.mark.parametrize(
    "change", ["server", "traced", "version", "request", "order", "reference"]
)
def test_negative_crossover(change):
    old, rows = schedule()
    if change == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "reference":
        old.pop()
    else:
        rows[0][change] = {
            "server": 1,
            "version": "after",
            "traced": False,
            "request": {},
        }[change]
    with pytest.raises(ValueError):
        summary(rows, old)
