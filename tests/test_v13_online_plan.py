import copy
import json

import pytest

from tools.v13 import online_plan as p


@pytest.fixture(scope="module")
def bundle():
    return p.load()


def test_locked_graph(bundle):
    g, records = bundle
    assert len(g) == 110 and len(records) == 14
    assert set(p.JOINS) == {"X10", "X11", "X12"}
    assert "tests/test_v13_online_plan.py" in p.bindings()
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
        nodes["X11"]["parents"].remove("Q08")
    elif kind == "cycle":
        nodes["Q01"]["parents"].append("C08")
    elif kind == "repair":
        nodes["Q03"]["repair"] = "unknown"
    elif kind == "inherited":
        nodes["R01"]["title"] = "deleted"
    else:
        a["online_bindings"].clear()
    with pytest.raises(ValueError):
        p.validate(a)


@pytest.mark.parametrize(
    "key,path,bad",
    [
        ("PANEL", ("lanes", "othello8", "shared", 1), 1),
        ("FEEDBACK", ("results", "Gen2-174", "target"), 0),
        ("FEEDBACK", ("results", "Combo171", "variance_controlled"), 111),
        ("DELTA", ("results", "Combo171", "queries"), 0),
        ("CI", ("global_release",), True),
        ("STREAM", ("panel",), "invalid"),
        ("SCORE", ("results", "Gen2-174", "orders", "forward", "u", "paid"), 561),
        ("AUDIT", ("results", "Combo171", "forward", "fair"), 0),
        (
            "MIDDLE",
            ("results", "Gen2-174", "orders", "reverse", "u_original", "extra_visits"),
            0,
        ),
        ("MODEL", ("folds", "othello", "train"), ["othello6"]),
        ("NUMERIC", ("results", "Combo171", "mlp", "cross_term"), 4),
        ("WALL", ("results", "Gen2-174", "forward", "totals", "native", "regret"), 11),
        ("SLOT", ("results", "Gen2-174", "total", "long", "coverage", "slots"), 1),
        ("ARENA", ("games", 0, "turns"), 99),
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
