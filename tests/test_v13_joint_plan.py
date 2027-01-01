import copy
import json

import pytest

from tools.v13 import joint_plan as p


@pytest.fixture(scope="module")
def bundle():
    return p.load()


def test_locked_graph(bundle):
    g, records = bundle
    assert len(g) == 130 and len(records) == 17
    assert set(p.JOINS) == {"X10", "X11", "X12"}
    assert "tests/test_v13_joint_plan.py" in p.bindings()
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
        nodes["X11"]["parents"].remove("K08")
    elif kind == "cycle":
        nodes["K01"]["parents"].append("C08")
    elif kind == "repair":
        nodes["K03"]["repair"] = "unknown"
    elif kind == "inherited":
        nodes["R01"]["title"] = "deleted"
    else:
        a["joint_bindings"].clear()
    with pytest.raises(ValueError):
        p.validate(a)


@pytest.mark.parametrize(
    "key,path,bad",
    [
        ("CI", ("global_release",), True),
        ("PANEL", ("lanes", "hex5", "actions"), 0),
        ("WALL", ("panels", 1), "bad"),
        ("FOLLOW", ("wall",), "bad"),
        ("DELTA", ("score",), "bad"),
        ("ARENA", ("results", "EXIT1", "contrasts", "GQ-A1", "wdl", 0), 32),
        ("REPLICA", ("veto", "extra_nodes"), 0),
        ("VETO", ("paired", "better"), 1),
        (
            "LIVE",
            ("lanes", "previous-Gen2-174-othello6.jsonl.gz", "0-veto4", "on_time"),
            95,
        ),
        ("SCORE", ("cases", "fresh-Gen2-174-0", "total", "proof4", "rows"), 0),
        ("HEADS_PLAY", ("games",), 0),
        ("HEADS_REPEAT", ("checks", 0, "equal_original"), True),
        ("OBSERVE_AUDIT", ("decisions",), 0),
        ("EXTENSION", ("eligible_for_release",), 0),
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
