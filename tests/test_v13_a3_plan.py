import pytest
from tools.v13 import a3_plan as p


def test_trace_and_impact():
    g = p.load()
    assert g["prototype"]["state"] == "DELIVERED" and not g["prototype"]["default"]
    assert {n["id"] for n in g["nodes"][-7:]} == set(p.OUTCOMES)
    impact = p.prior.impact(g, ["A3DATA"])
    assert {"A3MODEL", "A3CLOCK", "A3REVIEW", "A4REVIEW"} <= set(impact)
    assert "A3LEDGER" not in impact


def test_parent_and_path_protection():
    g = p.read(p.PLAN / "DAG.json")
    g["nodes"][-1]["parents"].remove("A3CLOCK")
    with pytest.raises((AssertionError, RuntimeError, ValueError), match="graph drift"):
        p.validate(g)


@pytest.mark.parametrize(
    "k",
    ["pairing", "seed", "reversals", "review", "binary", "ledger", "scope", "panel"],
)
def test_report_mutations(k):
    x = p.reports()
    if k == "pairing":
        x["MODEL"]["fits"][0]["order"] = "wrong"
    elif k == "seed":
        x["DELIVERY"]["models"]["TR"] = "replacement"
    elif k == "reversals":
        x["CONFIRM"]["strict"][0]["delta"] = 0
    elif k == "review":
        x["REVIEW"]["propose"] = True
    elif k == "binary":
        x["LIVE"]["zip"] = "wrong"
    elif k == "ledger":
        x["LEDGER"]["faults"]["late"] = 0
    elif k == "scope":
        x["DATA"]["eligible_for_release"] = 0
    else:
        x["LIVE"]["post_hoc"] = False
    with pytest.raises((AssertionError, RuntimeError, ValueError), match=k):
        p.check(x)
