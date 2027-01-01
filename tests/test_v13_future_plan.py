import copy
import json

import pytest

from tools.v13 import future_plan as p


@pytest.fixture(scope="module")
def bundle():
    return p.load()


def test_locked_graph(bundle):
    g, records = bundle
    assert len(g) == 120 and len(records) == 14
    assert set(p.JOINS) == {"X10", "X11", "X12"}
    assert "tests/test_v13_future_plan.py" in p.bindings()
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
        nodes["X11"]["parents"].remove("J08")
    elif kind == "cycle":
        nodes["J01"]["parents"].append("C08")
    elif kind == "repair":
        nodes["J03"]["repair"] = "unknown"
    elif kind == "inherited":
        nodes["R01"]["title"] = "deleted"
    else:
        a["mid_bindings"].clear()
    with pytest.raises(ValueError):
        p.validate(a)


@pytest.mark.parametrize(
    "key,path,bad",
    [
        ("CI", ("global_release",), True),
        ("PANEL", ("lanes", "hex5", "actions"), 0),
        ("SIGN_AUDIT", ("support", "othello", "zero_probability"), 0),
        ("HEAD", ("games",), 429),
        ("COST", ("gpu", "results", "Gen2-174", "total", "gate_rows"), 0),
        ("COST_MID", ("lanes", "othello6", 0, "nodes"), 0),
        ("CPU_FOLLOW", ("device",), "cuda"),
        ("CPU_ROUTED", ("source",), "edited"),
        (
            "CPU_SCORE",
            ("results", "Gen2-174", "total", "route", "preserve", "rows"),
            3388,
        ),
        ("CPU_SCORE", ("results", "Combo171", "total", "phase0", "U", "n"), 481),
        ("CPU_SCORE", ("results", "Combo171", "total", "fixed", "u", "rows"), 111),
        ("CPU_SCORE", ("results", "Gen2-174", "total", "subset", "n"), 480),
        ("CPU_SCORE", ("eligible_for_release",), 0),
    ],
)
def test_corrupt(bundle, key, path, bad):
    data = copy.deepcopy(bundle[1])
    d = data[key]
    for x in path[:-1]:
        d = d[x]
    d[path[-1]] = bad
    with pytest.raises(ValueError):
        p.check(data)
