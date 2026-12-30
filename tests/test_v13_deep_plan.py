import json
import pytest
from tools.v13 import deep_plan as g


def test_successor():
    graph, r = g.load()
    assert len(graph) == 82 and len(r) == 15
    assert "P02" in g.recovery.affected(graph, ["Y07"])


@pytest.mark.parametrize("fault", ["authority", "cycle", "previous", "join", "drop"])
def test_dag_drift(fault):
    plan = json.loads((g.PLAN / "DAG.json").read_text())
    nodes = {z["id"]: z for z in plan["nodes"]}
    if fault == "authority":
        plan["can_launch"] = True
    if fault == "cycle":
        nodes["Y01"]["parents"] = ["Y02"]
    if fault == "previous":
        nodes["C08"]["check"] = "waiver"
    if fault == "join":
        nodes["X10"]["parents"].remove("Y05")
    if fault == "drop":
        plan["nodes"].pop()
    with pytest.raises(ValueError):
        g.validate(plan)


@pytest.mark.parametrize(
    "fault",
    [
        "leak",
        "scope",
        "claim",
        "timing",
        "swap",
        "neural",
        "prior",
        "cost",
        "missing",
        "risk",
        "release",
        "trace",
        "replay",
        "pairing",
        "family",
        "quota",
        "score",
    ],
)
def test_report_drift(fault):
    _, r = g.load()
    if fault == "leak":
        r["relations"]["folds"]["othello"]["train"].append("othello6")
    if fault == "scope":
        r["p0fix"]["runs"]["release"]["cases"]["1"]["search"]["no_value"] = 1
    if fault == "claim":
        r["transfer"]["eligible_for_confirmation"] = True
    if fault == "timing":
        r["finalwall"]["breakdown"]["after_fixed"]["over"] += 1
    if fault == "swap":
        r["reopen"]["totals"]["ABA"]["toggle"]["cost"][0] += 1
    if fault == "neural":
        r["alternate"]["regret"]["kt_neural"] += 1
    if fault == "prior":
        r["p0a"]["timings"]["debug.baseline"]["wall"]["wrong"] = 0
    if fault == "cost":
        r["online"]["work"]["first"]["uniform_rows"] += 1
    if fault == "missing":
        r["train"]["games"].pop()
    if fault == "risk":
        r["required"]["rows"]["wall1"][0]["sims"] = 0
    if fault == "release":
        r["p0fix"]["runs"]["release"]["binary"] = "prior"
    if fault == "trace":
        r["transfer"]["independent"][0][2] -= 1
    if fault == "replay":
        r["tail"]["cases"].pop()
    if fault == "pairing":
        r["tail"]["cases"][0]["lane"] = "missing"
    if fault == "family":
        r["alternate"]["lanes"]["hex5"]["n"] *= 2
    if fault == "quota":
        r["online"]["results"][0]["picks"]["first"][0] = 0
    if fault == "score":
        r["tree"]["totals"]["first"] += 1
    with pytest.raises(ValueError):
        g.check(r)
