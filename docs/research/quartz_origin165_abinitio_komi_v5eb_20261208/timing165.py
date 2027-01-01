#!/usr/bin/env python3
"""Origin165 C05: paired complete-query CPU timing across six arms (23 lanes x 64 roots x 3 repeats)
plus Ab-Initio cache-velocity benchmark (w8/w16 vs w32 equal-CPU iteration ratios across ABINITIO8_165)."""

import argparse
import concurrent.futures
import gzip
import json
import math
import multiprocessing
import os
import sys
import time

import numpy as np

import engine165 as E

OUT = E.RUN / "timing165"
BUDGETS = (32, 128)
REPEATS = 3
ROOTS = 64
FIELDS = ("process", "stop", "init", "iters", "faults", "buckets", "reused", "chosen")


def arms():
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    return [
        ("b164_V2", E.BINARY164, E.BINARY164_SHA, {"QUARTZ161_V2": "1"}),
        ("b165_V2", E.BINARY165, b165, {"QUARTZ161_V2": "1"}),
        (
            "b165_reuse",
            E.BINARY165,
            b165,
            {"QUARTZ161_V2": "1", "QUARTZ163_TT_REUSE": "1"},
        ),
        ("b165_V5", E.BINARY165, b165, {"QUARTZ164_V5": "1"}),
        ("b165_V5eb", E.BINARY165, b165, {"QUARTZ165_V5_EB": "1"}),
        (
            "b165_V5eb_rb0",
            E.BINARY165,
            b165,
            {"QUARTZ165_V5_EB": "1", "QUARTZ163_TT_REUSE": "0"},
        ),
    ]


def test_roots(lane, count):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        return json.load(f)[:count]


def query(native, model, n, sd):
    before = E.minor_faults(native.p.pid)
    r = native.fixed(model, n, sd)
    after = E.minor_faults(native.p.pid)
    o162 = r["memory"].get("origin162") or {}
    o163 = r["memory"].get("origin163") or {}
    return (
        r["process_cpu_ns"],
        r["cpu_used_at_stop_ns"],
        r["initialization_cpu_ns"],
        r["iterations"],
        after - before,
        o162.get("tt_materialized_buckets", 256),
        o163.get("tt_reused_buckets", 0),
        r["chosen"]["move_id"],
    )


def timing_lane(lane):
    final = OUT / f"{lane}.npz"
    if final.exists():
        return dict(lane=lane, reused=True)
    E.protocol_log("lifetime")
    frozen = str(E.frozen_model(lane))
    roots = test_roots(lane, ROOTS)
    spec = arms()
    names = [a[0] for a in spec]
    data = {
        (f, n): np.zeros((ROOTS, len(BUDGETS), REPEATS), dtype=np.int64)
        for f in FIELDS
        for n in names
    }
    natives, lives, load = {}, {}, []
    try:
        for name, binary, digest, env in spec:
            E.bind_binary(binary, digest, kernel="transposed", extra_env=env)
            natives[name] = E.Native(OUT / "logs" / f"{lane}-{name}.jsonl")
            natives[name].open(lane, roots[0]["history"], features=False)
            natives[name].fixed(frozen, 8, E.seed("timing165-warm", lane, name))
            natives[name].forget()
        for i, root in enumerate(roots):
            for name in names:
                natives[name].open(lane, root["history"], features=False)
            load.append(os.getloadavg()[0])
            for j, n in enumerate(BUDGETS):
                for rep in range(REPEATS):
                    shift = (i + j + rep) % len(names)
                    for name in names[shift:] + names[:shift]:
                        out = query(
                            natives[name],
                            frozen,
                            n,
                            E.seed("timing165", lane, root["id"], n, rep),
                        )
                        for f, v in zip(FIELDS, out):
                            data[(f, name)][i, j, rep] = v
            for name in names:
                natives[name].forget()
    finally:
        for name, nat in natives.items():
            lives[name] = nat.close()
    arrays = {f"{f}__{n}": v for (f, n), v in data.items()}
    arrays["load"] = np.asarray(load)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name("pending_" + final.name)
    np.savez_compressed(tmp, **arrays)
    tmp.rename(final)
    E.write(
        OUT / f"{lane}.json",
        dict(
            schema="origin165_timing_panel/v1",
            lane=lane,
            roots=[r["id"] for r in roots],
            games=[r["game"] for r in roots],
            arms=names,
            lives=lives,
            npz_sha256=E.sha(final),
            native_cpu_ns=sum(v["cpu_ns"] for v in lives.values()),
            producer_sha256=E.sha(__file__),
        ),
    )
    print("TIMING165", lane, round(float(np.mean(load)), 1), flush=True)
    return dict(lane=lane)


def run_abinitio_speed():
    """Measure paired equal-CPU iteration ratios and fixed-N128 latency for AbInitio_w8/w16_G3 vs w32."""
    E.protocol_log("lifetime")
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    nat = E.Native(OUT / "logs" / "abinitio_speed.jsonl")
    lanes_out = {}
    try:
        for lane in E.ABINITIO8_165:
            rows = test_roots(lane, 32)
            with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
                budget_ns = int(json.load(f)["cpu_budget_ns"])
            m_map = dict(
                w8=str(E.abinitio_model(lane, 8, 3)),
                w16=str(E.abinitio_model(lane, 16, 3)),
                w32=str(E.frozen_model(lane)),
            )
            # Warmup
            for tag, mp in m_map.items():
                nat.open(lane, rows[0]["history"], features=False)
                nat.fixed(mp, 16, E.seed("absp-warm", lane, tag))
                nat.forget()
            iters = {k: [] for k in m_map}
            ns128 = {k: [] for k in m_map}
            order = ["w8", "w16", "w32"]
            for i, row in enumerate(rows):
                nat.open(lane, row["history"], features=False)
                rot = order[i % 3 :] + order[: i % 3]
                for tag in rot:
                    r_cpu = nat.cpu(
                        m_map[tag], budget_ns, E.seed("absp-cpu", lane, row["id"])
                    )
                    iters[tag].append(int(r_cpu["iterations"]))
                    r_fix = nat.fixed(
                        m_map[tag], 128, E.seed("absp-fix", lane, row["id"])
                    )
                    ns128[tag].append(int(r_fix["process_cpu_ns"]))
                nat.forget()
            lanes_out[lane] = dict(
                family=E.family(lane),
                budget_ns=budget_ns,
                mean_iters_w8=float(np.mean(iters["w8"])),
                mean_iters_w16=float(np.mean(iters["w16"])),
                mean_iters_w32=float(np.mean(iters["w32"])),
                iter_ratio_w8_vs_w32=float(
                    np.mean(iters["w8"]) / max(1e-9, np.mean(iters["w32"]))
                ),
                iter_ratio_w16_vs_w32=float(
                    np.mean(iters["w16"]) / max(1e-9, np.mean(iters["w32"]))
                ),
                median_ns128_w8=float(np.median(ns128["w8"])),
                median_ns128_w16=float(np.median(ns128["w16"])),
                median_ns128_w32=float(np.median(ns128["w32"])),
                speedup128_w8_vs_w32=float(
                    np.median(ns128["w32"]) / max(1.0, np.median(ns128["w8"]))
                ),
                speedup128_w16_vs_w32=float(
                    np.median(ns128["w32"]) / max(1.0, np.median(ns128["w16"]))
                ),
            )
            lr = lanes_out[lane]
            print(
                f"ABINITIO_SPEED {lane:16s}: iters(w8/w16/w32)={lr['mean_iters_w8']:.1f}/{lr['mean_iters_w16']:.1f}/{lr['mean_iters_w32']:.1f} "
                f"ratio=({lr['iter_ratio_w8_vs_w32']:.3f}x,{lr['iter_ratio_w16_vs_w32']:.3f}x)",
                flush=True,
            )
    finally:
        life = nat.close()

    # Family-macro geometric means across ABINITIO8_165
    fam_w8, fam_w16 = {}, {}
    for l, v in lanes_out.items():
        fam_w8.setdefault(v["family"], []).append(math.log(v["iter_ratio_w8_vs_w32"]))
        fam_w16.setdefault(v["family"], []).append(math.log(v["iter_ratio_w16_vs_w32"]))
    macro_w8 = math.exp(float(np.mean([np.mean(vs) for vs in fam_w8.values()])))
    macro_w16 = math.exp(float(np.mean([np.mean(vs) for vs in fam_w16.values()])))
    ab_action = ("chess", "gomoku15_omok")
    action_w8 = math.exp(
        float(
            np.mean([math.log(lanes_out[l]["iter_ratio_w8_vs_w32"]) for l in ab_action])
        )
    )
    action_w16 = math.exp(
        float(
            np.mean(
                [math.log(lanes_out[l]["iter_ratio_w16_vs_w32"]) for l in ab_action]
            )
        )
    )
    summary = dict(
        schema="origin165_abinitio_speed/v1",
        lanes=lanes_out,
        macro_iter_ratio_w8_vs_w32=macro_w8,
        macro_iter_ratio_w16_vs_w32=macro_w16,
        action_bound_iter_ratio_w8_vs_w32=action_w8,
        action_bound_iter_ratio_w16_vs_w32=action_w16,
        native_cpu_ns=life["cpu_ns"],
        producer_sha256=E.sha(__file__),
    )
    E.write(OUT / "ABINITIO_SPEED165.json", summary)
    print(
        f"ABINITIO_SPEED_DONE macro=({macro_w8:.3f}x,{macro_w16:.3f}x) action_bound=({action_w8:.3f}x,{action_w16:.3f}x)",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lane", action="append")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(
        args.lane or E.lanes(),
        key=lambda lane: -{"go": 3, "gomoku": 2}.get(E.family(lane), 1),
    )
    load0 = os.getloadavg()

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=ctx
        ) as pool:
            vals = list(pool.map(timing_lane, order))
        sp = run_abinitio_speed()
        return dict(
            lanes=vals,
            abinitio_macro=(
                sp["macro_iter_ratio_w8_vs_w32"],
                sp["macro_iter_ratio_w16_vs_w32"],
            ),
        )

    value, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "cost165" / f"timing-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="timing",
            argv=sys.argv[1:],
            workers=args.workers,
            lanes=order,
            cost=cost,
            result=value,
            load_at_start=load0,
            load_at_end=os.getloadavg(),
        ),
    )
    print("COMMAND165 timing", json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
