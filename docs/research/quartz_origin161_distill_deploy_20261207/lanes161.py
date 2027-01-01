#!/usr/bin/env python3
"""Per-lane (per game and network) table of the Origin161 results -> LANES161.json (report input, C10).

Rows: lane, family; C05 V/V2 complete-CPU ratio at N = 32/128; C06 queries above 1.5x budget (V_rm, V2); C07
certification per arm (selected width, validated) and the deployment choice, seed-mean typed regret on test roots
for L at widths 2/8/32/128 and LW/KS/KSW at width 8, N = 32/128; C09 raw score and completed games per matchup;
the student's gate level (C08/C09) and the C09 tie diagnosis (positions of 32 with a tied maximum visit count).
Per-lane numbers carry no interval here; the inferential statements are the six-family macros of the stage files.
"""

import gzip
import json

import numpy as np

import common161 as C
import engine161 as E

SEEDS = (1595101, 1595103, 1595107)
CELLS = (("L", 2), ("L", 8), ("L", 32), ("L", 128), ("LW", 8), ("KS", 8), ("KSW", 8))


def main():
    timing = C.read(C.RUN / "timing161" / "TIMING161.json")["per_lane"]
    fr = C.read(C.RUN / "learning161" / "frontier161" / "FRONTIER161.json")["per_lane"]
    students = C.read(C.RUN / "deploy161" / "DEPLOY161.json")["students"]
    ties = C.read(C.RUN / "games161" / "DIAG161_C09.json")["ties"]
    rows = {}
    for lane in E.lanes():
        reg = C.read(C.RUN / "regime161" / f"{lane}.json")
        over = {
            arm: sum(
                r["cpu_ns"] > 1.5 * r["budget_ns"]
                for m in reg["models"].values()
                for r in m["records"][arm]
            )
            for arm in ("V_rm", "V2")
        }
        meta = C.read(C.RUN / "learning161" / "frontier161" / f"{lane}.json")
        a = np.load(C.RUN / "learning161" / "frontier161" / f"{lane}.npz")
        names = meta["models"]
        regret = {}
        for arm, h in CELLS:
            idx = [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
            for j, n in enumerate((32, 128)):
                regret[f"{arm}{h}_N{n}"] = float(
                    a["test__regret_typed"][idx, j, :].mean()
                )
        with gzip.open(C.RUN / "games161" / f"{lane}.json.gz", "rt") as f:
            g = json.load(f)
        games = {}
        for r in g["records"]:
            cell = games.setdefault(
                r["matchup"], dict(completed=0, points=0.0, censored=0)
            )
            if r["status"] == "completed":
                cell["completed"] += 1
                cell["points"] += (1 + r["candidate_outcome"]) / 2
            elif r["status"] == "censored":
                cell["censored"] += 1
        for cell in games.values():
            cell["score"] = (
                cell["points"] / cell["completed"] if cell["completed"] else None
            )
        cert = fr[lane]["certification"]
        rows[lane] = dict(
            family=E.family(lane),
            timing_V_over_V2=dict(N128=timing[lane]["ratio_N128"]),
            over_1_5=over,
            certification={
                arm: dict(selected=c["selected"], validated=c["validated"])
                for arm, c in cert.items()
            },
            deploy=fr[lane]["deploy"],
            regret_test=regret,
            games=games,
            student_gate=dict(
                level=students[lane]["level"],
                timing_w32_over_student_N128=(
                    students[lane].get("timing_w32_over_student_N128") or {}
                ).get("ratio"),
            ),
            ties_of_32_positions={
                f"N{n}": dict(
                    tied=ties[str(n)]["per_lane"][lane],
                    one_visit_full=ties[str(n)]["one_visit_full_ties"][lane],
                )
                for n in (32, 128)
            },
        )
    C.write(
        C.D / "LANES161.json",
        dict(
            schema="origin161_lane_table/v1",
            lanes=rows,
            producer_sha256=C.sha(__file__),
        ),
    )
    print("LANES161", len(rows))


if __name__ == "__main__":
    main()
