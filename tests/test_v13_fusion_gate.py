import pytest
from tools.v13.fusion_gate import load, check


def test_scope():
    plan, records = load()
    assert len(plan["nodes"]) == 9
    assert not plan["can_launch"]
    assert set(records) == {
        "link",
        "cert",
        "reader",
        "capture",
        "observer",
        "value",
        "ablation",
    }


@pytest.mark.parametrize(
    "fault",
    [
        "orbits",
        "source",
        "weights",
        "promote",
        "leak",
        "label",
        "gate",
        "identity",
        "ablation",
        "join",
        "ledger",
    ],
)
def test_drift(fault):
    plan, r = load()
    if fault == "orbits":
        r["value"]["evaluation"][0] = r["value"]["calibration"][0]
    if fault == "source":
        r["link"]["joined"] = "x"
    if fault == "weights":
        r["value"]["model"] = "old"
    if fault == "promote":
        r["observer"]["eligible_for_release"] = True
    if fault == "leak":
        r["observer"]["folds"]["gomoku"]["train_lanes"].append("gomoku7")
    if fault == "label":
        r["cert"]["cases"][0]["safe"].append(999)
    if fault == "gate":
        plan["nodes"][-1]["parents"] = []
    if fault == "identity":
        r["value"]["results"][0]["regret"]["neural_value"] += 1
    if fault == "ablation":
        del r["ablation"]["results"]["neural_flip_uniform"]
    if fault == "join":
        plan["join"]["X10"].clear()
    if fault == "ledger":
        r["ablation"]["results"]["pair_value_reopen"][0]["regret"] += 1
        r["ablation"]["totals"]["pair_value_reopen"] += 1
    with pytest.raises(ValueError):
        check(plan, r)


def test_run_digests_are_distinct_from_formatted_source():
    plan, r = load()
    r["reader"]["source"] = plan["style_hashes"]["fusion_reader"][1]
    with pytest.raises(ValueError, match="code mismatch"):
        check(plan, r)
