import pytest
from tools.v13 import a4_plan as p


def test_bind():
    x = p.load()
    assert x["prototype"]["state"] == "DELIVERED" and x["prototype"]["default"] is False
    assert len(x["nodes"]) == 142 and len(x["followup"]) == 5
    affected = p.parent.prior.impact(x, ["A4VARIETY"])
    assert {"A4SIGNAL", "A4REVIEW", "A5REVIEW"} <= set(affected)
    assert "A4FAULT" not in affected


def test_break_link():
    x = p.read(p.PLAN / "DAG.json")
    x["nodes"][-1]["parents"].pop()
    with pytest.raises(ValueError, match="graph drift"):
        p.validate(x)


@pytest.mark.parametrize(
    "report,attr,bad,why",
    [
        ("MODEL", "rows", 0, "fit"),
        ("REVIEW", "independent", True, "screen"),
        ("FAULT", "physical_frames", 0, "fault"),
        ("CONFIRM", "panel", "wrong", "data"),
        ("DELIVERY", "rollback", None, "deployment"),
        ("REPLAY", "eligible_for_release", 0, "scope"),
        ("COST", "roots", 0, "certificates"),
        ("REVIEW", "late", 0, "replay"),
        ("REVIEW", "zip", "wrong", "shipment"),
    ],
)
def test_mutation(report, attr, bad, why):
    data = p.reports()
    data[report][attr] = bad
    with pytest.raises(ValueError, match=why):
        p.check(data)
