import copy
import json

import pytest

from tools.v13 import jan_plan as p


@pytest.fixture(scope="module")
def bundle():
    return p.load()


def test_locked_graph(bundle):
    g, records = bundle
    assert len(g) == 92 and len(records) == 20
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
        nodes["X11"]["parents"].remove("Z09")
    elif kind == "cycle":
        nodes["Z01"]["parents"].append("C08")
    elif kind == "repair":
        nodes["Z03"]["repair"] = "unknown"
    elif kind == "inherited":
        nodes["R01"]["title"] = "deleted"
    else:
        a["jan_bindings"].clear()
    with pytest.raises(ValueError):
        p.validate(a)


@pytest.mark.parametrize(
    "kind",
    [
        "flag",
        "cost",
        "quota",
        "identity",
        "regret",
        "censor",
        "parity",
        "oracle",
        "select",
        "events",
        "scope",
        "origin",
    ],
)
def test_bad_evidence(bundle, kind):
    a = copy.deepcopy(bundle[1])
    x = a["STREAM"]["runs"]["Combo171"]
    if kind == "flag":
        a["PROFILE"]["eligible_for_release"] = True
    elif kind == "cost":
        x["work"]["alternate"]["real"] += 1
    elif kind == "quota":
        x["masks"]["rank"]["othello8"][0] ^= 1
    elif kind == "identity":
        a["PARITY"]["binaries"].reverse()
    elif kind == "regret":
        x["totals"]["rank"]["total"] -= 1
    elif kind == "censor":
        next(g for g in a["ARENA"]["games"] if g["result"] == "C")["result"] = "D"
    elif kind == "parity":
        a["PARITY"]["virtual"]["different_action"] = 1
    elif kind == "oracle":
        x["oracle"] -= 1
    elif kind == "select":
        a["INDEPENDENT"]["zero_extra_suffix_gpu_work"] = False
    elif kind == "events":
        a["FRESH"]["events"].pop()
    elif kind == "scope":
        x["manifest"]["eligible_for_confirmation"] = True
    else:
        a["TRANSFER_LEVEL"]["primary"] = "refit"
    with pytest.raises(ValueError):
        p.check(a)


def test_evaluation_and_family_held_out(bundle):
    for failure in ("required", "fold", "counts"):
        a = copy.deepcopy(bundle[1])
        if failure == "required":
            a["DEFENSE"]["gpu"]["Gen2-174"]["rows"]["wall0"][0]["sims"] = 0
        elif failure == "fold":
            a["GAIN"]["folds"]["othello"]["train"].append("othello6")
        else:
            a["CONDITIONAL"]["results"]["Gen2-174"]["rank"]["tail"] = 0.0
        with pytest.raises(ValueError):
            p.check(a)
