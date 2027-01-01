#!/usr/bin/env python3
"""C10 closeout check: every published stage check passes (C06 with its correction check), the prediction audit covers
the sixteen frozen statements verbatim, the convergence labels follow from the R09 function on the recorded inputs,
the lane table has 23 lanes, the harness dry run keeps the inherited context count and never promotes P2, and the
NEXT163 contract names the open lines of CONVERGENCE162. Writes pending_stage_drafts/C10_CHECK.json."""

import json

import common162 as C
import convergence162 as V


def main():
    problems, out = [], {}
    for s in C.ORDER[:-1]:
        path = C.D / f"{s}_CHECK.json"
        if path.exists() and not C.read(path).get("pass"):
            problems.append(("stage check", s))
    corr = C.read(C.D / "C06_CORRECTION_CHECK.json")
    out["C06_correction_pass"] = bool(corr["pass"])
    if not corr["pass"]:
        problems.append("C06 correction check")
    frozen = C.read(C.D / "PREDICTIONS162_FROZEN.json")["predictions"]
    audit = C.read(C.D / "PREDICTIONS162.json")
    if set(audit["predictions"]) != set(frozen) or any(
        audit["predictions"][k]["statement"] != v for k, v in frozen.items()
    ):
        problems.append("prediction statements")
    out["predictions"] = audit["counts"]
    conv = C.read(C.D / "CONVERGENCE162.json")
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
            problems.append(("label", name))
    out["round_verdict"] = conv["round_verdict"]
    out["exploring"] = conv["exploring_lines"]
    lanes = C.read(C.D / "LANES162.json")["lanes"]
    out["lanes"] = len(lanes)
    if len(lanes) != 23:
        problems.append("lanes")
    dry = json.loads(
        (C.RUN / "pending_stage_drafts" / "HARNESS_DRY162.json").read_text()
    )
    out["harness_dry"] = {
        k: dry[k]
        for k in (
            "admitted_events",
            "diagnostic_events",
            "historical_contexts",
            "max_kl",
            "original_P2_promoted",
        )
    }
    if (
        dry["historical_contexts"]["retained162_contexts"] != 1191
        or dry["original_P2_promoted"]
    ):
        problems.append("harness")
    nxt = (C.RUN / "pending_stage_drafts" / "NEXT163.md").read_text().lower()
    for word in ("network repair", "per-lane", "low load", "replicate"):
        if word not in nxt:
            problems.append(("NEXT163 missing", word))
    final = dict(stage="C10", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C10_CHECK.json", final)
    print("C10_CHECK", json.dumps(dict(passed=not problems, problems=problems, **out)))


if __name__ == "__main__":
    main()
