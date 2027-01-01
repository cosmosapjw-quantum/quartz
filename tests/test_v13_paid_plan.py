import copy
import json

import pytest

from tools.v13 import paid_plan as p


@pytest.fixture(scope="module")
def bundle():
    return p.load()


def test_locked_graph(bundle):
    g, records = bundle
    assert len(g) == 100 and len(records) == 20
    assert set(p.JOINS) == {"X10", "X11", "X12"}
    for k in p.DEPS:
        assert {"C08", "F01", "P01", "P02"} <= p.recovery.affected(g, [k])


@pytest.mark.parametrize(
    "kind", ["launch", "edge", "cycle", "repair", "inherited", "digest"]
)
def test_changed_contract(kind):
    a = json.loads((p.PLAN / "DAG.json").read_text())
    nodes = {n["id"]: n for n in a["nodes"]}
    if kind == "launch":
        a["can_launch"] = True
    elif kind == "edge":
        nodes["X11"]["parents"].remove("W07")
    elif kind == "cycle":
        nodes["W01"]["parents"].append("C08")
    elif kind == "repair":
        nodes["W03"]["repair"] = "unknown"
    elif kind == "inherited":
        nodes["R01"]["title"] = "deleted"
    else:
        a["paid_bindings"].clear()
    with pytest.raises(ValueError):
        p.validate(a)


@pytest.mark.parametrize(
    "target,path,bad",
    [
        ("TRAIN", ("fits", 0, "steps"), 254),
        ("MEMGPU", ("binaries", 0), "unrelated"),
        ("DEADLINE", ("groups", "delayed", "base", "stage_deadline"), 1),
        ("EIGHT", ("results", "Combo171", "total", "loss_gpu"), 0),
        ("EXTRA", ("results", "Gen2-174", "totals", "buy"), 361),
        ("INDEPENDENT", ("results", "Combo171", "totals", "reopen", "regret"), 12),
        ("CONTINUE", ("results", "Combo171", "uncertainty", "sims"), 117489),
        ("PRODUCT", ("results", "Gen2-174", "orders", "forward", "fixed", "loss"), 44),
        ("FRESH", ("lanes", "hex5", "shared_orbits_paid"), 1),
        ("LIVE", ("eligible_for_release",), True),
    ],
)
def test_broken_evidence(bundle, target, path, bad):
    reports = copy.deepcopy(bundle[1])
    z = reports[target]
    for k in path[:-1]:
        z = z[k]
    z[path[-1]] = bad
    with pytest.raises(ValueError):
        p.check(reports)
