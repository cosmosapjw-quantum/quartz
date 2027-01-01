#!/usr/bin/env python3
"""C03: data, named references, pair teachers, typed generation cost, and the pilot FD gate.

Checks every lane's generation receipt, reference alignment and pair-teacher files, sums
the typed command costs, tabulates off-trajectory row counts (R04 correction), and
classifies the pilot derivative checks: the float64 horizon/step study (fd_gate159.py)
and the production float32 pilots (eps 0.01, 96 steps) of every trained lane.
"""

import glob
import gzip
import json
from pathlib import Path

import numpy as np

import common159 as C

RUN = C.RUN
OUT = RUN / "learning159"
LANES = sorted(
    p.name for p in (OUT / "data").iterdir() if not p.name.startswith("pending_")
)


def lane_record(lane):
    d = OUT / "data" / lane
    gen = C.read(d / "GEN159.json")
    rows = {s: gen[s]["rows"] for s in ("test", "calibration", "train", "train_off")}
    with gzip.open(OUT / "reference" / (lane + ".json.gz"), "rt") as f:
        ref = json.load(f)["records"]
    with gzip.open(d / "test.rows.json.gz", "rt") as f:
        test_ids = [r["id"] for r in json.load(f)]
    mt = C.read(d / "MTEACH159.json")
    pair_ok = all(
        C.sha(d / f"{s}_pair.npz") == mt["splits"][s]["npz_sha256"]
        for s in ("train", "calibration")
    )
    npz_ok = all(
        C.sha(d / f"{s}.npz") == gen[s]["npz_sha256"]
        for s in ("test", "calibration", "train", "train_off")
        if "npz_sha256" in gen[s]
    )
    tr = mt["splits"]["train"]
    return dict(
        rows=rows,
        reference_rows=len(ref),
        reference_aligned=[r["id"] for r in ref] == test_ids,
        pair_files_match=pair_ok,
        npz_receipts_match=npz_ok,
        pair_mean_iterations=dict(
            F=tr["mean_iterations_F"],
            M=tr["mean_iterations_M"],
            M_warmup_evaluations=tr["mean_warmup_evaluations_M"],
        ),
        gen_allin_cpu_s=gen["allin_cpu_ns"] / 1e9,
        mteach_allin_cpu_s=mt["allin_cpu_ns"] / 1e9,
    )


def fd_study(name="FD_GATE159.json"):
    v = C.read(RUN / "fd_gate159" / name)
    cells, table = [], {}
    for lane, horizons in v["lanes"].items():
        for h, r in horizons.items():
            for s in range(len(r["jvp"])):
                rel = {e: r["relative_error"][e][s] for e in r["relative_error"]}
                agreeing = [float(e) for e, x in rel.items() if x < 1e-6]
                cells.append(
                    dict(
                        lane=lane,
                        horizon=int(h),
                        seed_index=s,
                        jvp=r["jvp"][s],
                        largest_agreeing_eps=max(agreeing) if agreeing else None,
                        tangent_norm=r["tangent_norm"][s],
                    )
                )
    for h in sorted({c["horizon"] for c in cells}):
        sub = [c for c in cells if c["horizon"] == h]
        table[str(h)] = {
            str(e): sum(
                1
                for c in sub
                if c["largest_agreeing_eps"] is not None
                and c["largest_agreeing_eps"] >= e
            )
            for e in (1e-5, 1e-4, 1e-3, 1e-2)
        }
        table[str(h)]["cells"] = len(sub)
    worst = {}
    for h in v["lanes"][next(iter(v["lanes"]))]:
        worst[h] = {
            e: float(
                max(
                    lane[h]["relative_error"][e][s]
                    for lane in v["lanes"].values()
                    for s in range(3)
                )
            )
            for e in v["lanes"][next(iter(v["lanes"]))][h]["relative_error"]
        }
    return dict(
        activation=v.get("activation", "relu"),
        cells=cells,
        agreement_counts_by_horizon=table,
        worst_relative_error=worst,
        wall_seconds=v["wall_seconds"],
        producer_sha256=v["producer_sha256"],
    )


def production_pilots():
    rows, decisions = [], {}
    for f in sorted(glob.glob(str(OUT / "models/*/TRAIN159.json"))):
        lane = Path(f).parent.name
        t = C.read(f)
        decisions[lane] = {k: p.get("alpha") for k, p in t["pilots"].items()}
        for k, p in t["pilots"].items():
            if "endpoints" not in p:
                continue
            for a, b in zip(
                p["endpoints"][0]["derivative"],
                p["finite_difference_at_first_endpoint"],
            ):
                rows.append(abs(a - b) / max(abs(a), abs(b), 1e-12))
    rows = np.asarray(rows)
    accepted = {
        k: sum(1 for d in decisions.values() if d.get(k, 0) not in (0, 0.0, None))
        for k in ("K_w8", "K_w32", "pair_w32", "pair_initial_gradient")
    }
    return dict(
        lanes=len(decisions),
        comparisons=int(rows.size),
        median_relative_error=float(np.median(rows)),
        share_within_1e_2=float(np.mean(rows < 1e-2)),
        share_within_1e_1=float(np.mean(rows < 1e-1)),
        nonzero_alpha_lanes=accepted,
        decisions=decisions,
    )


def main():
    lanes = {lane: lane_record(lane) for lane in LANES}
    costs = []
    for f in sorted(glob.glob(str(RUN / "cost159/*.json"))):
        v = C.read(f)
        if v.get("command") in ("gen", "ref", "mteach", "prepare"):
            costs.append(
                dict(
                    file=Path(f).name,
                    command=v["command"],
                    cpu_s=v["cost"]["whole_command_cpu_s"],
                    wall_s=v["cost"]["wall_s"],
                    lanes=len(v.get("lanes", [])),
                )
            )
    typed = {}
    for c in costs:
        t = typed.setdefault(c["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0))
        t["cpu_s"] += c["cpu_s"]
        t["wall_s"] += c["wall_s"]
        t["invocations"] += 1
    off = {lane: r["rows"]["train_off"] for lane, r in lanes.items()}
    fd = fd_study()
    control = fd_study("FD_GATE159_softplus.json")
    pilots = production_pilots()
    passed = len(lanes) == 23 and all(
        r["reference_aligned"]
        and r["reference_rows"] == 256
        and r["pair_files_match"]
        and r["npz_receipts_match"]
        and r["rows"]["train"] == 2048
        for r in lanes.values()
    )
    value = dict(
        stage="C03",
        lanes=lanes,
        typed_data_cost=typed,
        cost_records=costs,
        off_rows=off,
        off_rows_total=int(sum(off.values())),
        fd_float64=fd,
        fd_float64_softplus_control=control,
        fd_producer_change=dict(
            relu_run_sha256=fd["producer_sha256"],
            control_run_sha256=control["producer_sha256"],
            current_sha256=C.sha(C.D / "fd_gate159.py"),
            reason="softplus control flag added after the ReLU run; the ReLU path is unchanged",
        ),
        production_pilots=pilots,
    )
    value["pass"] = bool(passed)
    value["fd_gate_verdict"] = (
        "implementation exact where no ReLU switching lies within eps; the unrolled objective is "
        "piecewise smooth, so the C4 premise of the R07 Hermite bound fails"
    )
    C.write(RUN / "pending_stage_drafts/C03_CHECK.json", value)
    print(
        "C03_CHECK",
        json.dumps(
            dict(
                passed=passed,
                typed=typed,
                off=off,
                fd=fd["agreement_counts_by_horizon"],
                pilots={k: v for k, v in pilots.items() if k != "decisions"},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
