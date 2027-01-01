#!/usr/bin/env python3
"""C09 independent recomputation of the headline numbers (shares no code with analysis159.py).

1. M1 point estimates (width h minus width 32, target F, N in {32, 128}) from the raw
   evaluation arrays: per root, mean over the three seeds; per lane, mean over roots; per
   family, mean over lanes; macro over six families.
2. Game score rates from the raw game records (completed games only), same macro.
3. A second bootstrap of M1 with another generator and a different resampling code path
   (game clusters drawn by index lists), to bound Monte-Carlo error of the reported interval.
Writes REVIEW159.json with every comparison and the largest absolute discrepancy.
"""

import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"
OUT = RUN / "learning159"


def family(lane):
    if lane.startswith("chess"):
        return "chess"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "gomoku"
    if lane.startswith("go"):
        return "go"
    return {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[
        lane
    ]


def lane_arrays(lane):
    meta = json.loads((OUT / "evaluation" / f"{lane}.json").read_text())
    z = np.load(OUT / "evaluation" / f"{lane}.npz")
    regret = z["regret_typed"]
    idx = {}
    for i, m in enumerate(meta["models"]):
        idx.setdefault((m["width"], m["target"]), []).append(i)
    return meta, regret, idx


def main():
    lanes = sorted(p.stem for p in (OUT / "evaluation").glob("*.json"))
    analysis = json.loads((OUT / "ANALYSIS159.json").read_text())
    rows, boot_rows = [], []
    rng = np.random.default_rng(20261207)
    for w in (2, 4, 8, 16):
        for n in (32, 128):
            fam, fam_boot = {}, {}
            for lane in lanes:
                meta, regret, idx = lane_arrays(lane)
                j = meta["budgets"].index(n)
                d = regret[idx[(w, "F")], j, :].mean(0) - regret[
                    idx[(32, "F")], j, :
                ].mean(0)
                fam.setdefault(family(lane), []).append(float(d.mean()))
                games = np.asarray(meta["games"])
                ids = np.unique(games)
                members = [np.flatnonzero(games == g) for g in ids]
                draws = []
                for _ in range(500):
                    pick = rng.integers(0, len(ids), len(ids))
                    sel = np.concatenate([members[p] for p in pick])
                    draws.append(d[sel].mean())
                fam_boot.setdefault(family(lane), []).append(np.asarray(draws))
            point = float(np.mean([np.mean(v) for v in fam.values()]))
            boot = np.mean([np.mean(v, axis=0) for v in fam_boot.values()], axis=0)
            reported = analysis["M1_equal_iterations_vs_w32_student"][f"w{w}"][str(n)]
            rows.append(
                dict(
                    width=w,
                    n=n,
                    recomputed=point,
                    reported=reported["value"],
                    abs_diff=abs(point - reported["value"]),
                )
            )
            boot_rows.append(
                dict(
                    width=w,
                    n=n,
                    recomputed_ci95=[
                        float(np.percentile(boot, 2.5)),
                        float(np.percentile(boot, 97.5)),
                    ],
                    reported_ci95=reported["ci95"],
                )
            )
    games = []
    if analysis.get("games"):
        records = {}
        for f in sorted((OUT / "games").glob("*.json.gz")):
            with gzip.open(f, "rt") as s:
                v = json.load(s)
            for r in v["records"]:
                if r["status"] == "completed":
                    records.setdefault((r["candidate"], r["baseline"]), {}).setdefault(
                        v["lane"], []
                    ).append((1 + r["candidate_outcome"]) / 2)
        for (cand, base), by_lane in sorted(records.items()):
            fam = {}
            for lane, xs in by_lane.items():
                fam.setdefault(family(lane), []).append(float(np.mean(xs)))
            point = float(np.mean([np.mean(v) for v in fam.values()]))
            reported = analysis["games"][f"{cand}_vs_{base}"]["score"]
            games.append(
                dict(
                    pairing=f"{cand}_vs_{base}",
                    recomputed=point,
                    reported=reported,
                    abs_diff=abs(point - reported),
                )
            )
    worst = max([r["abs_diff"] for r in rows] + [g["abs_diff"] for g in games])
    ci_gap = max(
        max(abs(a - b) for a, b in zip(r["recomputed_ci95"], r["reported_ci95"]))
        for r in boot_rows
    )
    value = dict(
        schema="origin159_independent_recomputation/v1",
        m1=rows,
        m1_bootstrap=boot_rows,
        games=games,
        max_point_discrepancy=worst,
        max_interval_endpoint_gap=ci_gap,
        verdict=("points agree" if worst < 1e-9 else "POINT DISCREPANCY")
        + (
            "; intervals agree within Monte-Carlo error"
            if ci_gap < 0.002
            else "; interval gap exceeds 0.002"
        ),
    )
    (RUN / "pending_stage_drafts").mkdir(exist_ok=True)
    (OUT / "REVIEW159.json").write_text(json.dumps(value, indent=1) + "\n")
    print(
        "REVIEW159",
        json.dumps(
            dict(
                max_point_discrepancy=worst,
                max_interval_endpoint_gap=ci_gap,
                verdict=value["verdict"],
            )
        ),
    )


if __name__ == "__main__":
    main()
