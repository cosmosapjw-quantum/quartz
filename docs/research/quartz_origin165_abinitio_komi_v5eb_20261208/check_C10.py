#!/usr/bin/env python3
"""Origin165 C10 closeout check: verifies R01-C09 stage checks, 15 frozen predictions verbatim,
mechanical R09 convergence labels, 23-lane table, MathHarness165 dry run (1,251 contexts, P2 unpromoted,
judgments excluded from scores), and NEXT166.md coverage of all exploring lines."""

import json
import sys

import common165 as C
import convergence165 as V


def main():
    problems, out = [], {}
    for s in C.ORDER[:-1]:
        p = C.D / f"{s}_CHECK.json"
        if not p.exists() or not C.read(p).get("pass"):
            problems.append(("stage_check", s))
    out["prior_checks_passed"] = 19 - sum(
        1 for x in problems if isinstance(x, tuple) and x[0] == "stage_check"
    )

    frozen_list = C.read(C.D / "PREDICTIONS165_FROZEN.json")["predictions"]
    frozen = {x["id"]: x["criterion"] for x in frozen_list}
    audit = C.read(C.D / "PREDICTIONS165.json")
    if set(audit["predictions"]) != set(frozen) or any(
        audit["predictions"][k]["criterion"] != v for k, v in frozen.items()
    ):
        problems.append("prediction_criteria_mismatch")
    out["predictions"] = audit["counts"]

    conv = C.read(C.D / "CONVERGENCE165.json")
    for name, line in conv["lines"].items():
        if name == "P2":
            continue
        above = line.get("refuted_above_r", bool(line["refuted"]))
        want, _ = V.label(
            line["previous"],
            line["effect_bound"],
            line["r"] or 1.0,
            above,
            line["new_mechanism"],
            line["open_start"],
            line["open_end"],
            line["engineering_only"],
        )
        if want != line["verdict"]:
            problems.append(("convergence_label_mismatch", name, want, line["verdict"]))
    out["round_verdict"] = conv["round_verdict"]
    out["exploring_lines"] = conv["exploring_lines"]

    lanes = C.read(C.D / "LANES165.json")["lanes"]
    out["lanes"] = len(lanes)
    if len(lanes) != 23:
        problems.append("lanes_count")

    dry = json.loads((C.RUN / "pending_stage_drafts/HARNESS_DRY165.json").read_text())
    out["harness_dry"] = {
        k: dry[k]
        for k in (
            "admitted_events",
            "diagnostic_events",
            "historical_contexts",
            "max_kl",
            "original_P2_promoted",
            "judgments_enter_scores",
        )
    }
    if (
        dry["historical_contexts"]["retained165_contexts"] != 1251
        or dry["original_P2_promoted"]
        or dry["judgments_enter_scores"]
        or dry["max_kl"] > 0.025 + 1e-12
    ):
        problems.append("harness_dry_invariants")

    nxt = (C.D / "NEXT166.md").read_text().lower()
    for word in ("go13_cn", "go13_jp", "abinitio", "v5_eb", "p2"):
        if word not in nxt:
            problems.append(("NEXT166_missing", word))

    final = dict(stage="C10", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts/C10_CHECK.json", final)
    print(
        "C10_CHECK",
        json.dumps(dict(passed=not problems, problems=problems, **out)),
        flush=True,
    )
    if problems:
        sys.exit(2)


if __name__ == "__main__":
    main()
