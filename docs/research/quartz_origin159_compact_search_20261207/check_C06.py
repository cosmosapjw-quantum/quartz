#!/usr/bin/env python3
"""C06: GPU student training receipts, width-typed model size and held-out fit, pilot and grid selections.

Every number is read from TRAIN159.json receipts and the exported model bytes. The
calibration-grid selector (C03 reserve) picks, per lane and width, the K-grid coefficient
with the lowest seed-mean calibration loss; it uses no test row.
"""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

import common159 as C

RUN = C.RUN
OUT = RUN / "learning159"
FAM = lambda l: (
    "chess"
    if l.startswith("chess")
    else "gomoku"
    if l.startswith("gomoku") or l == "rapfi15"
    else "go"
    if l.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l]
)
GRID = {"F": 0.0, "K025": 0.25, "K050": 0.5, "K075": 0.75, "K100": 1.0}


def macro(per_lane):
    fam = {}
    for lane, value in per_lane.items():
        fam.setdefault(FAM(lane), []).append(value)
    return float(np.mean([np.mean(v) for v in fam.values()]))


def main():
    receipts = {
        Path(f).parent.name: C.read(f)
        for f in sorted(glob.glob(str(OUT / "models/*/TRAIN159.json")))
    }
    files_ok, bytes_by_width, fit, cost, selection, arms = True, {}, {}, {}, {}, {}
    for lane, t in receipts.items():
        for name, r in t["models"].items():
            raw = (OUT / "models" / lane / (name + ".bin")).read_bytes()
            files_ok &= (
                hashlib.sha256(raw).hexdigest() == r["sha256"]
                and len(raw) == r["bytes"]
            )
        for w in (2, 4, 8, 16, 32):
            rows = [
                r
                for r in t["models"].values()
                if r["width"] == w and r["target"] == "F"
            ]
            bytes_by_width.setdefault(f"w{w}", {})[lane] = rows[0]["bytes"]
            for split in ("test", "calibration", "train_F"):
                for metric in ("ce", "mse", "top1_agreement"):
                    fit.setdefault(f"w{w}", {}).setdefault(f"{split}_{metric}", {})[
                        lane
                    ] = float(np.mean([r["metrics"][split][metric] for r in rows]))
        for w in (8, 32):
            cal = {
                g: np.mean(
                    [
                        r["metrics"]["calibration"]["loss"]
                        for r in t["models"].values()
                        if r["width"] == w and r["target"] == g
                    ]
                )
                for g in GRID
            }
            best = min(cal, key=cal.get)
            selection.setdefault(f"w{w}", {})[lane] = dict(
                target=best,
                alpha=GRID[best],
                calibration_loss={g: float(v) for g, v in cal.items()},
                pilot_alpha=t["pilots"][f"K_w{w}"]["alpha"],
            )
        for target in sorted({r["target"] for r in t["models"].values()}):
            for w in (8, 32):
                rows = [
                    r
                    for r in t["models"].values()
                    if r["width"] == w and r["target"] == target
                ]
                if rows:
                    arms.setdefault(f"w{w}_{target}", {})[lane] = float(
                        np.mean([r["metrics"]["test"]["ce"] for r in rows])
                    )
        cost[lane] = t["cost"]
    size = {
        w: dict(family_macro_bytes=macro(v), min=min(v.values()), max=max(v.values()))
        for w, v in bytes_by_width.items()
    }
    fit_macro = {w: {k: macro(v) for k, v in d.items()} for w, d in fit.items()}
    arm_macro = {k: macro(v) for k, v in arms.items() if len(v) == len(receipts)}
    grid_counts = {
        w: {g: sum(1 for s in d.values() if s["target"] == g) for g in GRID}
        for w, d in selection.items()
    }
    totals = dict(
        gpu_wall_seconds=float(sum(c["wall_seconds"] for c in cost.values())),
        process_cpu_seconds=float(sum(c["process_cpu_seconds"] for c in cost.values())),
        optimizer_updates=int(sum(c["optimizer_updates"] for c in cost.values())),
        pilot_and_setup_wall_seconds=float(
            sum(c["pilot_and_setup_wall_seconds"] for c in cost.values())
        ),
        gpu_peak_memory_bytes_max=int(
            max(c["gpu_peak_memory_bytes"] for c in cost.values())
        ),
        device=next(iter(receipts.values()))["device"],
        torch=next(iter(receipts.values()))["torch"],
    )
    passed = (
        files_ok
        and len(receipts) == 23
        and all(len(t["models"]) == 63 for t in receipts.values())
    )
    value = dict(
        stage="C06",
        lanes=len(receipts),
        models=sum(len(t["models"]) for t in receipts.values()),
        files_match_receipts=bool(files_ok),
        bytes_by_width=bytes_by_width,
        size_macro=size,
        fit_by_width=fit,
        fit_macro=fit_macro,
        test_ce_macro_by_arm=arm_macro,
        calibration_grid_selection=selection,
        calibration_grid_counts=grid_counts,
        training_cost_by_lane=cost,
        training_cost_total=totals,
    )
    value["pass"] = bool(passed)
    C.write(RUN / "pending_stage_drafts/C06_CHECK.json", value)
    print(
        "C06_CHECK",
        json.dumps(
            dict(
                passed=passed,
                size=size,
                fit={
                    w: {k: round(v, 4) for k, v in d.items() if k.startswith("test")}
                    for w, d in fit_macro.items()
                },
                arms={k: round(v, 4) for k, v in arm_macro.items()},
                grid=grid_counts,
                totals=totals,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
