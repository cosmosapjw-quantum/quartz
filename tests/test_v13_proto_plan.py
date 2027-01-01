import copy
import pytest
from tools.v13 import proto_plan as p


def test_overlay():
    g, r = p.load()
    assert len(g) == 130 and len(r) == 11
    assert p.build()["prototype"]["state"] == "DELIVERED"
    assert "P01" in p.h.recovery.affected(g, ["K05"])


@pytest.mark.parametrize("change", ["promotion", "digest", "parents", "binary", "node"])
def test_refuse(change):
    a = p.build()
    if change == "promotion":
        a["can_publish"] = True
    elif change == "digest":
        a["prototype_bindings"].clear()
    elif change == "binary":
        a["prototype"]["sha256"] = "0" * 64
    elif change == "node":
        a["nodes"][0]["work"] = "skip"
    else:
        a["nodes"][-1]["parents"] = []
    with pytest.raises(ValueError):
        p.validate(a)


@pytest.mark.parametrize(
    "name,keys,value",
    [
        ("REPLAY", ("replica", "intervals"), 55679),
        ("RETEST", ("metadata", "adapter"), "changed"),
        ("LEDGER", ("cohorts", "k04", "results", "GQ4", "X", "unused"), 0),
        ("HEADS", ("advance_for_development",), False),
        ("ARENA", ("eligible_for_confirmation",), 0),
        ("OVERRIDE", ("certified",), 0),
        ("INTEGRATION", ("results", "GQ4", "wdl", 0), 0),
        ("ARENA_PLAN", ("old_orbits",), 0),
        ("LEDGER_BOUNDARY", ("comparisons",), 0),
        ("LIVE", ("lanes", "previous-Gen2-174-othello6.jsonl.gz", "0-fast4", "n"), 95),
    ],
)
def test_changed(name, keys, value):
    r = copy.deepcopy(p.records())
    d = r[name]
    for key in keys[:-1]:
        d = d[key]
    d[keys[-1]] = value
    with pytest.raises(ValueError):
        p.check(r)
