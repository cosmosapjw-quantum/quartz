#!/usr/bin/env python3
"""C05 reserve: seed-unanimous calibration routing, then untouched test readout."""

import json, time
from pathlib import Path
import research157 as r

RULE = {
    "id": "N157-C05",
    "criterion": "choose M iff CE(M)-CE(F)<0 on calibration for every fixed seed; else F",
    "seeds": [1575101, 1575103, 1575107],
    "selection_split": "calibration",
    "test_role": "evaluation only",
    "claim": "finite calibration dominance for every convex mixture of the three evaluated seeds; no population guarantee",
}


def ce(row):
    if "policy_ce" in row:
        return row["policy_ce"]
    if "ce" in row:
        return row["ce"]
    raise KeyError(("known heldout CE field missing", sorted(row)))


def run():
    r.guard()
    out = r.RUN / "teacher_route157"
    out.mkdir(exist_ok=True)
    rule = out / "RULE157.json"
    current = {
        "rule": RULE,
        "source_sha256": r.sha(__file__),
        "plan_sha256": r.sha(r.PLAN),
    }
    if rule.exists():
        assert r.read(rule) == current
    else:
        r.write(rule, current)
    receipt = out / "ROUTE157.json"
    if receipt.exists():
        old = r.read(receipt)
        assert old["rule_sha256"] == r.sha(rule)
        for p, h in old["fit_identities"].items():
            assert r.sha(p) == h
        return old
    selected = {}
    identities = {}
    fits = {}
    for lane in r.lanes():
        differences = []
        for sd in r.SEEDS:
            for label in ("F", "M"):
                p = r.model(lane, sd, label).with_suffix(".fit.json")
                f = r.read(p)
                assert f["plan_sha256"] == r.sha(r.PLAN) and f["status"] == "completed"
                fits[lane, sd, label] = f
                identities[str(p)] = r.sha(p)
            differences.append(
                ce(fits[lane, sd, "M"]["heldout_reference"]["calibration"])
                - ce(fits[lane, sd, "F"]["heldout_reference"]["calibration"])
            )
        selected[lane] = {
            "label": "M" if max(differences) < 0 else "F",
            "calibration_differences": differences,
            "worst_seed_difference": max(differences),
        }
    # Complete selection record is saved before any test metric is read.
    r.write(
        out / "SELECTED157.json",
        {
            "rule_sha256": r.sha(rule),
            "selected": selected,
            "selection_uses_test": False,
        },
    )
    rows = []
    for lane in r.lanes():
        label = selected[lane]["label"]
        for sd in r.SEEDS:
            baseline = ce(fits[lane, sd, "F"]["heldout_reference"]["test"])
            candidate = ce(fits[lane, sd, label]["heldout_reference"]["test"])
            rows.append(
                {
                    "lane": lane,
                    "family": r.family(lane),
                    "seed": sd,
                    "selected": label,
                    "F_test_ce": baseline,
                    "selected_test_ce": candidate,
                    "gain": baseline - candidate,
                }
            )
    families = {
        fam: sum(x["gain"] for x in rows if x["family"] == fam)
        / sum(x["family"] == fam for x in rows)
        for fam in set(x["family"] for x in rows)
    }
    result = {
        "schema": "origin157_seed_unanimous_teacher_route/v1",
        "rule_sha256": r.sha(rule),
        "selected_sha256": r.sha(out / "SELECTED157.json"),
        "fit_identities": identities,
        "rows": rows,
        "selected_lanes_M": [k for k, v in selected.items() if v["label"] == "M"],
        "family_test_ce_gains": families,
        "macro_test_ce_gain": sum(families.values()) / len(families),
        "status": "finite_calibration_selected_mutation_reserve",
        "claim": "heldout finite panel only; no strength credit, no population CI",
    }
    r.write(receipt, result)
    return result


if __name__ == "__main__":
    v = run()
    print(
        json.dumps(
            {
                k: v[k]
                for k in (
                    "status",
                    "selected_lanes_M",
                    "family_test_ce_gains",
                    "macro_test_ce_gain",
                )
            }
        )
    )
