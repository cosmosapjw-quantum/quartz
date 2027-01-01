#!/usr/bin/env python3
"""Origin159 interleaved paired CPU timing: kernel panel (C08) and width panel (C07).

Each arm is one native process bound to one executable, kernel and model for the whole
lane, so no measured search follows a model switch (the first search of each process,
which carries the bind, is a discarded warm-up). For every root, budget and repeat the
arms run the same seed in a rotated order. Per arm and lane: minimum CPU over repeats per
(root, budget); per-root OLS slope in iterations (c_iter) and the N = 512 CPU; paired
per-root log-ratios against the reference arm; root bootstrap (2,000) inside lanes; lanes
within family; six families equal. Run on a quiet machine; the load average is recorded.

usage: timing159.py kernel|width
"""

import gzip
import json
import os
import sys
import time

import numpy as np

import engine159 as E
import research159 as R

BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
REPEATS = 3
ROOTS = 16
B = 2000
PANELS = {
    "kernel": dict(
        reference="binary157",
        arms=[
            ("binary157", E.BINARY157, E.BINARY157_SHA, None, "frozen"),
            ("reference159", E.BINARY159, None, "reference", "frozen"),
            ("transposed159", E.BINARY159, None, "transposed", "frozen"),
        ],
    ),
    "width": dict(
        reference="w32",
        arms=[("frozen32", E.BINARY159, None, "transposed", "frozen")]
        + [
            (f"w{h}", E.BINARY159, None, "transposed", f"w{h}_F_s1595101")
            for h in (2, 4, 8, 16, 32)
        ],
    ),
}


def model_path(lane, spec):
    return (
        str(E.frozen_model(lane))
        if spec == "frozen"
        else str(R.OUT / "models" / lane / (spec + ".bin"))
    )


def lane_panel(panel, lane, out):
    spec = PANELS[panel]
    with gzip.open(R.OUT / "data" / lane / "test.rows.json.gz", "rt") as f:
        roots = json.load(f)[:ROOTS]
    natives, binds, warm = {}, {}, {}
    for name, binary, digest, kernel, model in spec["arms"]:
        E.bind_binary(binary, digest, kernel=kernel)
        natives[name] = E.Native(out / "logs" / f"{lane}-{name}.jsonl")
    names = [a[0] for a in spec["arms"]]
    models = {a[0]: model_path(lane, a[4]) for a in spec["arms"]}
    cpu = {n: np.zeros((ROOTS, len(BUDGETS), REPEATS), dtype=np.int64) for n in names}
    iters = {n: np.zeros((ROOTS, len(BUDGETS)), dtype=np.int64) for n in names}
    load = []
    try:
        for name in names:  # warm-up search: binds the model once per process
            natives[name].open(lane, roots[0]["history"], features=False)
            r = natives[name].fixed(models[name], 8, E.seed("timing-warm", lane, name))
            warm[name] = r["cpu_used_at_stop_ns"]
            binds[name] = (
                natives[name]._binding["receipt"]["binding_process_cpu_ns"]
                if natives[name]._binding
                else None
            )
        for i, root in enumerate(roots):
            for name in names:
                natives[name].open(lane, root["history"], features=False)
            load.append(os.getloadavg()[0])
            for j, n in enumerate(BUDGETS):
                for rep in range(REPEATS):
                    shift = (i + j + rep) % len(names)
                    for name in names[shift:] + names[:shift]:
                        r = natives[name].fixed(
                            models[name], n, E.seed("timing", lane, root["id"], n, rep)
                        )
                        cpu[name][i, j, rep] = r["cpu_used_at_stop_ns"]
                        iters[name][i, j] = r["iterations"]
    finally:
        lives = {name: nat.close() for name, nat in natives.items()}
    return dict(
        cpu=cpu,
        iters=iters,
        binds=binds,
        warm=warm,
        load=load,
        lives=lives,
        bytes={n: os.path.getsize(models[n]) for n in names},
    )


def summarise(panel, raw):
    spec = PANELS[panel]
    ref = spec["reference"]
    names = [a[0] for a in spec["arms"]]
    out = {}
    for lane, d in raw.items():
        m = {
            n: d["cpu"][n].min(axis=2).astype(float) for n in names
        }  # (roots, budgets)
        x = np.asarray(BUDGETS, dtype=float)
        slope = {
            n: np.array([np.polyfit(x, m[n][i], 1)[0] for i in range(ROOTS)])
            for n in names
        }
        intercept = {
            n: np.array([np.polyfit(x, m[n][i], 1)[1] for i in range(ROOTS)])
            for n in names
        }
        valid = np.all(
            [slope[n] > 0 for n in names], axis=0
        )  # a root enters slope ratios only if every arm's slope is positive
        out[lane] = dict(
            family=E.family(lane),
            bytes=d["bytes"],
            bind_cpu_ns=d["binds"],
            load_mean=float(np.mean(d["load"])),
            c_iter_ns={n: float(np.median(slope[n])) for n in names},
            c_init_ns={n: float(np.median(intercept[n])) for n in names},
            roots_with_positive_slopes=int(valid.sum()),
            log_ratio_slope={
                n: (np.log(slope[n][valid]) - np.log(slope[ref][valid])).tolist()
                for n in names
            },
            log_ratio_n512={
                n: (np.log(m[n][:, -1]) - np.log(m[ref][:, -1])).tolist() for n in names
            },
            log_ratio_n1={
                n: (np.log(m[n][:, 0]) - np.log(m[ref][:, 0])).tolist() for n in names
            },
            iterations_exact=all(
                bool((d["iters"][n] == np.asarray(BUDGETS)[None, :]).all())
                for n in names
            ),
        )
    rng = np.random.default_rng(1595888)
    macro = {}
    for key in ("log_ratio_slope", "log_ratio_n512", "log_ratio_n1"):
        macro[key] = {}
        for n in names:
            fam, boot = {}, {}
            for lane, s in out.items():
                v = np.asarray(s[key][n])
                draws = rng.integers(0, len(v), size=(B, len(v)))
                fam.setdefault(s["family"], []).append(v.mean())
                boot.setdefault(s["family"], []).append(v[draws].mean(1))
            point = float(np.mean([np.mean(v) for v in fam.values()]))
            bb = np.mean([np.mean(v, axis=0) for v in boot.values()], axis=0)
            macro[key][n] = dict(
                ratio=float(np.exp(point)),
                ci95=[
                    float(np.exp(np.percentile(bb, 2.5))),
                    float(np.exp(np.percentile(bb, 97.5))),
                ],
                families={f: float(np.exp(np.mean(v))) for f, v in fam.items()},
            )
    return out, macro


def main():
    panel = sys.argv[1]
    R.guard()
    out = E.RUN / "timing159" / panel
    out.mkdir(parents=True, exist_ok=True)
    start, cpu0 = time.perf_counter(), time.process_time()
    load0 = os.getloadavg()
    raw = {}
    for lane in E.lanes():
        raw[lane] = lane_panel(panel, lane, out)
        print(
            "TIMING159",
            panel,
            lane,
            "load",
            round(float(np.mean(raw[lane]["load"])), 2),
            flush=True,
        )
    lanes, macro = summarise(panel, raw)
    np.savez_compressed(
        out / "TIMING159_raw.npz",
        **{
            f"{lane}__{n}": raw[lane]["cpu"][n]
            for lane in raw
            for n in raw[lane]["cpu"]
        },
    )
    value = dict(
        schema="origin159_interleaved_timing/v1",
        panel=panel,
        reference=PANELS[panel]["reference"],
        arms=[
            dict(name=a[0], binary=str(a[1]), kernel=a[3], model=a[4])
            for a in PANELS[panel]["arms"]
        ],
        budgets=BUDGETS,
        repeats=REPEATS,
        roots_per_lane=ROOTS,
        bootstrap=B,
        lanes=lanes,
        macro=macro,
        load_at_start=load0,
        load_at_end=os.getloadavg(),
        wall_seconds=time.perf_counter() - start,
        driver_cpu_seconds=time.process_time() - cpu0,
        producer_sha256=E.sha(__file__),
        native_cpu_seconds=sum(
            life.get("cpu_ns", 0) for d in raw.values() for life in d["lives"].values()
        )
        / 1e9,
        estimator=(
            "min over repeats per (root, budget); per-root OLS slope; paired per-root log-ratios vs the "
            "reference arm; root bootstrap within lane; family macro"
        ),
    )
    E.write(out / "TIMING159.json", value)
    for key, rows in macro.items():
        for n, r in rows.items():
            print(
                f"TIMING159 {panel} {key:16s} {n:14s} ratio={r['ratio']:.4f} [{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]",
                flush=True,
            )


if __name__ == "__main__":
    main()
