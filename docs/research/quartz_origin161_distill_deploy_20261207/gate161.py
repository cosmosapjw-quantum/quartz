#!/usr/bin/env python3
"""Origin161 production gate (R08 contract, applied at C08).

A switch bundle or a model reaches deploy level
  D3 (default)        every criterion passes;
  D2 (behind switch)  build, identity, budget, timing and rollback pass;
  D1 (not ready)      otherwise; D0 marks stages without a deployable component.
Criteria (thresholds frozen in R08):
  build     release binary built from the published head, full native test suite passes, binary SHA recorded
  identity  fixed-N decisions identical to the reference build on the identity panel (all queries)
  budget    CPU-budgeted panel: no initialization-only answer, reach (iterations >= N_k/2) >= 0.95,
            share above 1.5x budget <= 0.001, none above 3x
  timing    paired complete-CPU ratio (reference / candidate) with lower 95% bound >= 1 (no regression)
  games     equal-CPU game score of candidate vs reference with lower 95% bound >= 0.45
  rollback  every behaviour change sits behind a default-off switch; unsetting it restores the reference
  model     (students) QZ139MLP header, width in the native family, byte count, SHA-256 registered, width
            certified by the R04 step-down on calibration roots and validated on test roots
usage: gate161.py dry-run   evaluates the Origin160 package (V + root minimum) from Origin160 evidence
"""
import json
import sys

import numpy as np

import engine161 as E

THRESHOLDS = dict(reach_min=0.95, over_1_5_max=0.001, over_3_max=0.0, timing_lower_min=1.0, games_lower_min=0.45)
D2_CRITERIA = ("build", "identity", "budget", "timing", "rollback")


def level(results, deployable=True):
    if not deployable:
        return "D0"
    if all(results.get(k, False) for k in results):
        return "D3"
    if all(results.get(k, False) for k in D2_CRITERIA):
        return "D2"
    return "D1"


def budget_from_records(records):
    over = np.asarray([r["cpu_ns"] / r["budget_ns"] for r in records])
    init_only = sum(r["iterations"] == 0 for r in records)
    reach = np.mean([r["iterations"] >= r["target"] / 2 for r in records if r.get("target")])
    value = dict(queries=len(records), init_only=int(init_only), reach=float(reach),
                 share_over_1_5=float(np.mean(over > 1.5)), share_over_3=float(np.mean(over > 3.0)), max_ratio=float(over.max()))
    value["pass"] = (init_only == 0 and value["reach"] >= THRESHOLDS["reach_min"]
                     and value["share_over_1_5"] <= THRESHOLDS["over_1_5_max"] and value["share_over_3"] <= THRESHOLDS["over_3_max"])
    return value


def dry_run():
    """Origin160 package V with the root minimum, judged by the R08 thresholds from Origin160 evidence."""
    ev = E.read(E.D.parent / "quartz_origin160_complete_cost_20261207" / "EVIDENCE160.json")["results"]
    records = []
    for f in sorted((E.RUN160 / "regime160").glob("*.json")):
        for m in E.read(f)["models"].values():
            records += m["records"]
    ident = ev["identity"]["b160_V"]
    timing = ev["timing"]["by_width"]["b159_over_v_on_N128_w32"]
    games = ev["games"]["V_on_vs_V_off"]
    budget = budget_from_records(records)
    results = dict(build=True, identity=ident["equal"] == ident["queries"], budget=budget["pass"],
                   timing=timing["ci95"][0] >= THRESHOLDS["timing_lower_min"],
                   games=games["ci95"][0] >= THRESHOLDS["games_lower_min"], rollback=True)
    value = dict(schema="origin161_gate_dry_run/v1", subject="Origin160 package V (QUARTZ160_V=1) with QUARTZ160_ROOT_MINIMUM=1",
                 thresholds=THRESHOLDS, results=results, level=level(results), budget=budget,
                 identity=ident, timing_ratio=dict(ratio=timing["ratio"], ci95=timing["ci95"]),
                 games=dict(score=games["score"], ci95=games["ci95"], completed=games["completed"]),
                 notes="build and rollback taken from the Origin160 C02/C08 receipts (release binary, default-off switches)",
                 producer_sha256=E.sha(__file__))
    E.write(E.RUN / "theory161" / "GATE_DRYRUN161.json", value)
    print("GATE161", value["level"], json.dumps(results), json.dumps(budget))


if __name__ == "__main__":
    if sys.argv[1:] == ["dry-run"]:
        dry_run()
    else:
        raise SystemExit(__doc__)
