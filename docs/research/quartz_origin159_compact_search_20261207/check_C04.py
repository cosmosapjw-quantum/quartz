#!/usr/bin/env python3
"""C04: native_head159 build, unit tests, dense/union bit identity, Origin158 regression, credit invariants.

Reads the receipts written by `head159.py equiv` and the build log; recomputes nothing
that needs timing. Active-action statistics come from the union summaries.
"""

import json
import re
from pathlib import Path

import numpy as np

import common159 as C

RUN = C.RUN
EQ = RUN / "head159/EQUIVALENCE159.json"
FAM = lambda l: (
    "chess"
    if l.startswith("chess")
    else "gomoku"
    if l.startswith("gomoku") or l == "rapfi15"
    else "go"
    if l.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l]
)


def main():
    eq = C.read(EQ)
    build = Path(
        "/home/cosmosapjw/quantum/research/quartz159_head_build.log"
    ).read_text()
    tests = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed", build)
    inputs = C.read(
        RUN.parent
        / "quartz_origin158_variance_reuse_run_20261206/head158/INPUTS158.json"
    )["inputs"]
    ratios, setup = {}, {"dense": [], "union": []}
    for item in inputs:
        for layout in ("dense", "union"):
            s = C.read(
                RUN / "head159/equiv" / item["key"] / f"uniform4.{layout}.summary.json"
            )
            setup[layout].append(s["cpu_after_setup"] - s["cpu_at_entry"])
            if layout == "union":
                ratios.setdefault(FAM(item["lane"]), []).append(
                    s["a_active"] / s["a_full"]
                )
    fam = {f: float(np.mean(v)) for f, v in ratios.items()}
    credit = [r for r in eq["results"] if "invariants" in r]
    dense_credit = [r for r in credit if r["layout"] == "dense"]
    refresh_counts = sorted(len(r["invariants"]["refresh_steps"]) for r in dense_credit)
    checks = dict(
        binary_sha=C.sha(RUN / "native159/head159") == eq["binary"]["sha256"],
        unit_tests=dict(
            results=[tuple(map(int, t)) for t in tests],
            ok=bool(tests)
            and all(int(f) == 0 for _, f in tests)
            and sum(int(p) for p, _ in tests) == 6,
        ),
        dense_union_identical=f"{eq['identical_pairs']}/{eq['pairs']}",
        origin158_regression_identical=f"{eq['regression_identical']}/{eq['regression_pairs']}",
        credit_invariants=f"{eq['credit_invariants_ok']}/{eq['credit_traces']}",
        credit_min_slack=min(
            r["invariants"]["min_credit"] - r["invariants"]["bound"] for r in credit
        ),
        credit_final_min=min(r["invariants"]["final_credit"] for r in credit),
        refreshes_per_trajectory=dict(
            min=refresh_counts[0],
            median=float(np.median(refresh_counts)),
            max=refresh_counts[-1],
            at_frontier=sum(c == 9 for c in refresh_counts),
            inputs=len(refresh_counts),
        ),
        active_fraction_family=fam,
        active_fraction_macro=float(np.mean(list(fam.values()))),
        setup_cpu_seconds_median=dict(
            dense=float(np.median(setup["dense"])),
            union=float(np.median(setup["union"])),
            note="single untimed-protocol run under load; indicative only, C05 measures",
        ),
    )
    passed = (
        checks["binary_sha"]
        and checks["unit_tests"]["ok"]
        and eq["identical_pairs"] == eq["pairs"] == 345
        and eq["regression_identical"] == eq["regression_pairs"] == 276
        and eq["credit_invariants_ok"] == eq["credit_traces"] == 138
        and checks["credit_min_slack"] >= 0
        and checks["credit_final_min"] > 0
    )
    value = dict(
        stage="C04",
        checks=checks,
        equivalence_sha256=C.sha(EQ),
        source_sha256=C.sha(C.D / "native_head159/src/main.rs"),
    )
    value["pass"] = bool(passed)
    C.write(RUN / "pending_stage_drafts/C04_CHECK.json", value)
    print("C04_CHECK", json.dumps(value)[:2500], flush=True)


if __name__ == "__main__":
    main()
