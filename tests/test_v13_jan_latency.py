from copy import deepcopy
import pytest
from tools.v13 import jan_latency as j


def test_request_timing():
    req = j.d.request("hex5", [], j.d.A, 2, True, "wall")
    req["require_evaluator"] = False
    x = j.request(req, "virtual")
    assert "budget_reserve_us" not in x and x["budget_scope"] == "search"
    assert req == j.request(req, "wall") and req["budget_reserve_us"] == 1250


def test_three_late_kinds_and_strict_equality():
    rows = []
    for search, server, rtt in [(8, 8, 8), (8.1, 8.2, 9), (8, 8.01, 8.1), (7, 8, 8.1)]:
        x = dict(
            rtt_ns=round(rtt * 1e6),
            reply=dict(
                sims_total=50,
                wall_ms=search,
                request_wall_ms=server,
                chosen_idx=1,
                deadline_miss=search > 6.75,
            ),
        )
        rows.append(dict(pair=[x, x]))
    z = j.summarize(rows, "wall")["after"]
    assert [
        z[k] for k in ("rtt_over", "late_search", "late_server", "late_delivery")
    ] == [3, 1, 1, 1]


@pytest.mark.parametrize(
    "key",
    [
        "chosen_idx",
        "root_value",
        "visit_probs",
        "sims_total",
        "blocks",
        "next_legal_count",
        "gpu_blocks",
        "focus_blocks",
        "next_is_terminal",
        "early_stopped",
    ],
)
def test_reject_virtual_divergence(key):
    x = dict(
        reply=dict(
            chosen_idx=1,
            root_value=0.2,
            visit_probs=[[1, 1.0]],
            sims_total=32,
            blocks=2,
            next_legal_count=3,
            gpu_blocks=0,
            focus_blocks=0,
            next_is_terminal=False,
            early_stopped=False,
        )
    )
    y = deepcopy(x)
    y["reply"][key] = None
    with pytest.raises(ValueError):
        j.compare([x, y], "virtual")


def test_replicates_aggregate_before_cross_key_statistics():
    from tools.v13.jan_latency_audit import paired

    rows = []
    for i, diffs in enumerate([[1, 1, 2, -400], [-20, -20, -20, 10]]):
        for d in diffs:
            a = dict(rtt_ns=500, reply=dict(sims_total=100, wall_ms=1))
            b = dict(rtt_ns=500 + d, reply=dict(sims_total=100, wall_ms=1))
            rows.append(dict(i=i, pair=[a, b]))
    assert paired(rows)["delta_rtt_ns"] == dict(median=-9.5, lower=1, equal=0, higher=1)
    with pytest.raises(ValueError):
        paired(rows[:-1])


def test_request_residual_interval():
    from tools.v13.jan_latency_audit import outside_search

    z = dict(
        budget_us=8000,
        budget_reserve_us=1250,
        search_budget_us=6749,
        request_wall_ms=8.1,
        wall_ms=6.0,
    )
    assert outside_search(z) == (2098001, 2099000)
    z["search_budget_us"] = 50
    with pytest.raises(ValueError):
        outside_search(z)
    z["search_budget_us"] = 6751
    with pytest.raises(ValueError):
        outside_search(z)


def test_gpu_interval_rejects_wrong_scope():
    from tools.v13.jan_latency_gpu import summarize

    row = dict(
        lane="x",
        model="example",
        rtt_ns=8_000_001,
        response=dict(
            clock="wall",
            budget_scope="request",
            budget_us=8000,
            budget_reserve_us=1250,
            search_budget_us=6740,
            request_wall_ms=7.95,
            wall_ms=6.60,
        ),
    )
    result = summarize([row])
    assert len(result["events"]) == 1 and result["above_reserve"] == 1
    row["response"]["clock"] = "virtual"
    with pytest.raises(ValueError):
        summarize([row])
