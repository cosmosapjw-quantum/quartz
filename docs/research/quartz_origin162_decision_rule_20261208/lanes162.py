#!/usr/bin/env python3
"""Per-lane (per game and network) table of the Origin162 results -> LANES162.json (report input, C10).

Rows: lane, family; C05 V2/lazy complete-CPU ratio at N = 32/128 and median touched buckets; C05 queries above
1.5x budget (V2, V3); C06 frozen-network rule effects on test roots (engine move as baseline, C07 correction), tie
shares and override counts; C07 certification per arm and the deployment choice under the engine rule and the
hybrid rule, seed-mean typed regret of L at widths 2/8/32/128 and LW/KS/KSW at width 8 under both; C08 student
level; C09 raw score, completed games and median entry per move over the budget per matchup.
Per-lane numbers carry no interval; the inferential statements are the six-family macros of the stage files.
Derived from lanes161.py.
"""

import gzip
import json

import numpy as np

import analysis162 as A
import common162 as C
import engine162 as E

SEEDS = (1595101, 1595103, 1595107)
CELLS = (("L", 2), ("L", 8), ("L", 32), ("L", 128), ("LW", 8), ("KS", 8), ("KSW", 8))


def main():
    timing = C.read(C.RUN / "timing162" / "TIMING162.json")["per_lane"]
    frozen = C.read(C.RUN / "learning162" / "FROZEN162.json")
    st = C.read(C.RUN / "learning162" / "STUDENTS162.json")["rules"]
    deploy = C.read(C.RUN / "deploy162" / "DEPLOY162.json")
    rows = {}
    for lane in E.lanes():
        reg = C.read(C.RUN / "regime162" / f"{lane}.json")
        over = {
            arm: sum(
                r["cpu_ns"] > 1.5 * r["budget_ns"]
                for m in reg["models"].values()
                for r in m["records"][arm]
            )
            for arm in ("V2", "V3")
        }
        meta, a = A.load_frontier(lane)
        names = meta["models"]
        regret = {}
        for rule in ("last", "hybrid"):
            for arm, h in CELLS:
                idx = [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
                for j, n in enumerate((32, 128)):
                    regret[f"{rule}_{arm}{h}_N{n}"] = float(
                        a[f"test__regret_{rule}"][idx, j, :].mean()
                    )
        games = {}
        path = C.RUN / "games162" / f"{lane}.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as f:
                g = json.load(f)
            for r in g["records"]:
                cell = games.setdefault(
                    r["matchup"],
                    dict(completed=0, points=0.0, censored=0, entry_over_budget=[]),
                )
                if r["status"] == "completed":
                    cell["completed"] += 1
                    cell["points"] += (1 + r["candidate_outcome"]) / 2
                elif r["status"] == "censored":
                    cell["censored"] += 1
                cell["entry_over_budget"].append(
                    (
                        r["entry_median_ns"]["candidate"] / g["cpu_budget_ns"],
                        r["entry_median_ns"]["baseline"] / g["cpu_budget_ns"],
                    )
                )
            for cell in games.values():
                cell["score"] = (
                    cell["points"] / cell["completed"] if cell["completed"] else None
                )
                e = np.asarray(cell.pop("entry_over_budget"))
                cell["entry_median_over_budget"] = dict(
                    candidate=float(np.median(e[:, 0])),
                    baseline=float(np.median(e[:, 1])),
                )
        rows[lane] = dict(
            family=E.family(lane),
            timing_V2_over_lazy=dict(
                N32=timing[lane]["ratio_lazy_process_N32"],
                N128=timing[lane]["ratio_lazy_process_N128"],
                buckets_median=timing[lane]["buckets_median"]["b162_lazy"],
            ),
            over_1_5=over,
            frozen_rule_effects={k: v for k, v in frozen["per_lane"][lane].items()},
            ties={n: frozen["ties"][n][lane] for n in ("32", "128")},
            certification={
                rule: {
                    arm: dict(selected=c["selected"], validated=c["validated"])
                    for arm, c in st[rule]["per_lane"][lane]["certification"].items()
                }
                for rule in ("last", "hybrid")
            },
            deploy={rule: st[rule]["deploy"][lane] for rule in ("last", "hybrid")},
            regret_test=regret,
            games=games,
            student_gate=dict(
                level=deploy["students"][lane]["level"],
                kappa_N128=(
                    deploy["students"][lane].get("kappa_student_over_L32") or {}
                ).get("N128"),
            ),
        )
    C.write(
        C.D / "LANES162.json",
        dict(
            schema="origin162_lane_table/v1",
            lanes=rows,
            producer_sha256=C.sha(__file__),
        ),
    )
    print("LANES162", len(rows))


if __name__ == "__main__":
    main()
