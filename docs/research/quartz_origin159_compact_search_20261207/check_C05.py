#!/usr/bin/env python3
"""C05: head timing panels (directions A and B) — receipts, invariants and typed effects.

Checks the fixed-96 and CPU-threshold panels written by head159.py: cell counts, stop
reasons, Origin158 native invariants, dense/union weight identity inside the fixed panel,
the inherited CPU-budget rule against Origin158's budgets, and collects the effects.
"""

import json

import numpy as np

import common159 as C

RUN = C.RUN
H = RUN / "head159"
B158 = (
    RUN.parent
    / "quartz_origin158_variance_reuse_run_20261206/head158/CPU_BUDGETS158.json"
)


def main():
    budgets = C.read(H / "CPU_BUDGETS159.json")
    fixed = C.read(H / "FIXED_PANEL159.json")
    cpu = C.read(H / "CPU_PANEL159.json")
    analysis = C.read(H / "HEAD_ANALYSIS159.json")
    checks = {}
    checks["cells"] = dict(fixed=fixed["cells"], cpu=cpu["cells"], expected=69 * 10 * 3)
    stops = {}
    for mode, panel in (("fixed", fixed), ("cpu", cpu)):
        for r in panel["receipts"]:
            stops.setdefault(mode, {}).setdefault(r["native"]["stop_reason"], 0)
            stops[mode][r["native"]["stop_reason"]] += 1
    checks["stop_reasons"] = stops
    checks["native_invariants"] = all(
        r["native"]["max_reuse_unselected_forward_calls"] == 0
        and r["native"]["max_fused_selected_calls"] == 0
        for p in (fixed, cpu)
        for r in p["receipts"]
    )
    checks["fixed_updates_96"] = all(
        r["native"]["updates"] == 96 for r in fixed["receipts"]
    )
    pairs = {}
    for r in fixed["receipts"]:
        c = r["cell"]
        pairs.setdefault((c["window"], c["key"], c["arm"]), {})[c["layout"]] = r[
            "weights_sha256"
        ]
    checks["fixed_panel_dense_equals_union"] = (
        f"{sum(v['dense'] == v['union'] for v in pairs.values())}/{len(pairs)}"
    )
    windows = {}
    for r in fixed["receipts"]:
        c = r["cell"]
        windows.setdefault((c["key"], c["arm"], c["layout"]), set()).add(
            r["weights_sha256"]
        )
    checks["fixed_panel_windows_identical"] = sum(
        len(v) == 1 for v in windows.values()
    ) == len(windows)
    old = C.read(B158)["budgets"] if B158.exists() else {}
    ratio = [
        budgets["budgets"][k] / old[k]
        for k in budgets["budgets"]
        if k in old and old[k] > 0
    ]
    checks["budget_ratio_vs_origin158"] = (
        dict(
            median=float(np.median(ratio)),
            min=float(min(ratio)),
            max=float(max(ratio)),
            inputs=len(ratio),
        )
        if ratio
        else None
    )
    effects = {}
    for mode, comps in analysis["comparisons"].items():
        for c in comps:
            effects[f"{mode}:{c['candidate']}|{c['baseline']}"] = dict(
                cpu_saving=c["cpu_saving"],
                test_ce_gain=c["test_ce_gain"],
                updates=c["mean_updates"],
                base_updates=c["mean_base_updates"],
            )
    passed = (
        fixed["cells"] == cpu["cells"] == 2070
        and checks["native_invariants"]
        and checks["fixed_updates_96"]
        and checks["fixed_panel_dense_equals_union"].split("/")[0]
        == checks["fixed_panel_dense_equals_union"].split("/")[1]
        and checks["fixed_panel_windows_identical"]
    )
    value = dict(
        stage="C05",
        checks=checks,
        effects=effects,
        binary=fixed["binary"],
        panel_child_cpu_seconds=dict(
            fixed=fixed["whole_panel_child_cpu_seconds"],
            cpu=cpu["whole_panel_child_cpu_seconds"],
        ),
    )
    value["pass"] = bool(passed)
    C.write(RUN / "pending_stage_drafts/C05_CHECK.json", value)
    key = [
        "fixed:cv_credit1.dense|uniform4.dense",
        "cpu:cv_credit1.dense|uniform4.dense",
        "fixed:uniform4.union|uniform4.dense",
        "cpu:uniform4.union|uniform4.dense",
        "fixed:cv_adaptive1.dense|uniform4.dense",
        "cpu:cv_adaptive1.dense|uniform4.dense",
    ]
    print(
        "C05_CHECK",
        json.dumps(
            dict(passed=passed, checks=checks, effects={k: effects.get(k) for k in key})
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
