"""Cost attribution must reject cancellation and endpoint substitution."""

import pytest
from tools.v13 import proto_ledger as p


def sample():
    return dict(
        tree=11,
        wrapped=1,
        terminal=0,
        fallback=7,
        hit=4,
        prior_hit=0,
        requested=6,
        cache_saved=1,
        batches=[1, 4],
        sent=5,
        calls=2,
        consumed=3,
    )


def test_tree_requests_include_cpu_and_reused_calls():
    c = p.cost(sample(), [1, 4], 5)
    assert c["tree"] == 11
    assert c["unused"] == 2
    assert c["reuse"] == 1
    assert c["fallback"] == 7
    assert c["sent"] == 5


@pytest.mark.parametrize(
    "field,bad",
    [
        ("tree", 10),
        ("wrapped", 12),
        ("fallback", 5),
        ("prior_hit", 1),
        ("requested", 5),
        ("cache_saved", True),
        ("terminal", -1),
        ("consumed", 5),
        ("batches", [2, 3]),
        ("batches", [1, 4, 0]),
        ("calls", 3),
        ("sent", 4),
    ],
)
def test_reject_counter_drift(field, bad):
    with pytest.raises(ValueError):
        p.cost(dict(sample(), **{field: bad}), [1, 4], 5)


def test_meter_rejects_padding_and_zero_batch():
    with pytest.raises(ValueError):
        p.cost(sample(), [1, 4], 6)
    with pytest.raises(ValueError):
        p.cost(dict(sample(), batches=[0, 5]), [0, 5], 5)


def test_skip_is_not_an_inference():
    c = p.cost(dict.fromkeys(p.COUNTERS, 0) | {"batches": []}, [], 0)
    assert sum(c.values()) == 0


def test_odd_restart_boundary():
    from tools.v13.proto_ledger_boundary import summarize

    rows = [
        dict(
            index=i,
            caps={
                str(n): dict(blocks=n, sims=16 * n, work=sample())
                for n in [1, 2, 3, 4, 10]
            },
        )
        for i in range(17)
    ]
    assert summarize(rows)["3"]["sims"] == {48: 17}
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    rows[0]["caps"]["1"]["sims"] = 17
    with pytest.raises(ValueError):
        summarize(rows)


def test_cluster_must_preserve_both_seats():
    from tools.v13.proto_ledger_audit import summarize

    with pytest.raises(ValueError):
        summarize("GQ4", {0: [{"black": True}, {"black": True}]}, {}, {})
