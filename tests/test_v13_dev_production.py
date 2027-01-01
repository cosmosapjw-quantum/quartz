import json
import sys
import pytest
from tools.v13 import dev_production as p


def test_dag_and_joins():
    g, reports = p.load()
    assert len(g) == 69 and len(reports) == 17
    assert set(p.r.load_plan()) <= set(g)
    for k, node in p.JOINS.items():
        assert node in g[k]["parents"]
    assert not p.r.affected(g, ["X04"]).intersection({"B09", "X03", "X05"})
    assert {"C08", "F01", "P01", "P02"} <= p.r.affected(g, ["X04"])
    assert "C08" not in p.r.affected(g, ["X14"])


@pytest.mark.parametrize("case", ["cycle", "old", "join", "pin", "permission"])
def test_refuse_relaxation(case):
    obj = json.loads((p.PLAN / "DAG.json").read_text())
    g = {n["id"]: n for n in obj["nodes"]}
    if case == "cycle":
        g["X04"]["parents"].append("X12")
    if case == "old":
        g["A02"]["check"] = "skip"
    if case == "join":
        g["C08"]["parents"].remove("X12")
    if case == "pin":
        obj["joint"]["per_lane_p95_us_max"] += 1
    if case == "permission":
        obj["can_publish"] = True
    with pytest.raises(ValueError):
        p.validate(obj)


@pytest.mark.parametrize(
    "case",
    [
        "receipt",
        "seat",
        "slots",
        "overlap",
        "teacher",
        "veto",
        "metric",
        "promotion",
        "defense",
        "binary",
        "retained",
        "tally",
        "panel",
    ],
)
def test_refuse_record_drift(case):
    _, reports = p.load()
    if case == "receipt":
        reports["boundary"]["eligible_for_confirmation"] = True
    if case == "seat":
        reports["return"]["games"].pop()
    if case == "slots":
        reports["equal"]["serial"]["exact12"]["work_per_one_replicate"]["cap_A"][
            "slots"
        ] += 1
    if case == "overlap":
        reports["common-audit"]["common_subset"] = False
    if case == "teacher":
        reports["matched"]["fits"][0]["verified_reload"] = False
    if case == "veto":
        reports["veto"]["cases"][0]["selected_result"]["replies"] = [0]
    if case == "tally":
        reports["crossover"]["cells"]["after_on"]["late"] += 1
    if case == "panel":
        reports["crossover"]["reference"] = "0" * 64
    if case == "promotion":
        reports["candidate_decisions"]["promotion"] = True
    if case == "defense":
        reports["tactical"]["returned"]["cases"][0]["executed"]["replies"] = [0]
    if case == "retained":
        reports["tactical"]["repeats"]["debug.after"]["counts"] = {"success": 10}
    if case == "binary":
        reports["post_patch"]["binary_sha256"] = "0" * 64
    if case == "metric":
        reports["cross"]["comparison"]["sensitivity"]["macro_mse"]["delta"] *= -1
    with pytest.raises(ValueError):
        p.check_reports(reports)


def test_planner_cannot_launch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dev_production", "--require", "C08"])
    monkeypatch.setattr(p.r, "state", lambda: ({}, {}, "0" * 64, []))
    with pytest.raises(SystemExit, match="HOLD"):
        p.main()
