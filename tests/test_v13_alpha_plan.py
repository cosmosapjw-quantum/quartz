from copy import deepcopy
import pytest
from tools.v13 import alpha_plan as p


def test_alpha_contract():
    plan = p.load()
    assert plan["prototype"]["state"] == "DELIVERED"
    assert len(plan["nodes"]) == 130
    assert plan["prototype"]["commit"] == p.SHIP
    assert "P01" in p.impact(plan, ["K05"])


@pytest.mark.parametrize(
    "k", ["can_publish", "release", "source", "sha", "next", "edge", "default"]
)
def test_mutation(k):
    plan = p.build()
    if k == "can_publish":
        plan[k] = True
    elif k == "release":
        plan[k] = "GO"
    elif k == "source":
        plan["alpha2_bindings"].clear()
    elif k == "sha":
        plan["prototype"]["sha256"] = "0" * 64
    elif k == "edge":
        plan["nodes"][-1]["parents"] = []
    elif k == "default":
        plan["prototype"]["default"] = True
    else:
        plan["followup"][0]["parents"] = ["missing"]
    with pytest.raises(ValueError):
        p.validate(plan)


@pytest.mark.parametrize(
    "name,keys,val",
    [
        ("BENCH", ("replay", "post"), 127931),
        ("LEARN", ("fits", 0, "steps"), 0),
        ("GPU", ("cells", 0, "exact"), False),
        ("NATIVE", ("games", "hex5", "positions"), 0),
        ("PLAY", ("clock", "n"), 31164),
        ("PLAY", ("opening_overlap",), 1),
        ("PLAY", ("design", "binary"), "x"),
        ("PLAY_COMPARE", ("play",), "x"),
        ("CAUSE", ("observed",), 0),
        ("TRANSPORT", ("fitted",), True),
        ("WIRE", ("ns", "native"), 0),
        ("DELIVERY", ("tested", 0, "blocks"), 0),
        ("PLAY_PLAN", ("eligible_for_confirmation",), 0),
    ],
)
def test_report_mutation(name, keys, val):
    r = deepcopy(p.data())
    x = r[name]
    for k in keys[:-1]:
        x = x[k]
    x[keys[-1]] = val
    with pytest.raises(ValueError):
        p.check(r)
