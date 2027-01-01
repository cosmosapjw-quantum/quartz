#!/usr/bin/env python3
"""Origin159 regime-typed CPU panel (R10 validation, C08).

Budgets are set before the panel from the interleaved timing data of roots 0-15 of each
lane: C_k = c0^q99 + N_k * c_it^q99, with c0 the minimum CPU of a 1-iteration search and
c_it the per-root OLS slope, q99 over the 16 roots. The panel then runs CPU-budgeted
searches on held-out test roots 16-79 for N_k in {8, 32, 128}, for the frozen h = 32 model
(kernel panel, transposed arm) and the width-8 student (width panel). Pass: >= 95% of
queries reach >= N_k/2 logical iterations and none ends initialization-only.
"""

import gzip
import json
import os
import time

import numpy as np

import engine159 as E
import research159 as R

TARGETS = (8, 32, 128)
ROOTS = range(16, 80)
SOURCES = {
    "frozen32": ("kernel", "transposed159", "frozen"),
    "w8": ("width", "w8", "w8_F_s1595101"),
}


def budgets_from_timing():
    out = {}
    for arm, (panel, name, model) in SOURCES.items():
        raw = np.load(E.RUN / "timing159" / panel / "TIMING159_raw.npz")
        budgets = np.asarray((1, 2, 4, 8, 16, 32, 64, 128, 256, 512), dtype=float)
        for lane in E.lanes():
            m = raw[f"{lane}__{name}"].min(axis=2).astype(float)  # (roots, budgets)
            slopes = np.array(
                [np.polyfit(budgets, m[i], 1)[0] for i in range(m.shape[0])]
            )
            c0, cit = (
                float(np.percentile(m[:, 0], 99)),
                float(np.percentile(slopes, 99)),
            )
            out.setdefault(arm, {})[lane] = dict(
                c0_q99_ns=c0,
                c_it_q99_ns=cit,
                model=model,
                budgets_ns={str(k): c0 + k * cit for k in TARGETS},
            )
    return out


def main():
    R.guard()
    R.bind()
    plan = budgets_from_timing()
    out = E.RUN / "regime159"
    out.mkdir(parents=True, exist_ok=True)
    E.write(
        out / "REGIME_BUDGETS159.json",
        dict(
            schema="origin159_regime_budgets/v1",
            targets=TARGETS,
            rule="C_k = c0^q99 + N_k c_it^q99 from timing roots 0-15",
            plan=plan,
        ),
    )
    records, start, native_cpu_ns = [], time.perf_counter(), 0
    for arm, lanes in plan.items():
        for lane, spec in lanes.items():
            model = (
                str(E.frozen_model(lane))
                if spec["model"] == "frozen"
                else str(R.OUT / "models" / lane / (spec["model"] + ".bin"))
            )
            with gzip.open(R.OUT / "data" / lane / "test.rows.json.gz", "rt") as f:
                rows = json.load(f)
            native = E.Native(out / "logs" / f"{lane}-{arm}.jsonl")
            try:
                native.open(lane, rows[0]["history"], features=False)
                native.fixed(
                    model, 8, E.seed("regime-warm", lane, arm)
                )  # bind once, unmeasured
                for i in ROOTS:
                    native.open(lane, rows[i]["history"], features=False)
                    for k in TARGETS:
                        r = native.cpu(
                            model,
                            spec["budgets_ns"][str(k)],
                            E.seed("regime", lane, arm, rows[i]["id"], k),
                        )
                        records.append(
                            dict(
                                arm=arm,
                                lane=lane,
                                family=E.family(lane),
                                root=rows[i]["id"],
                                target=k,
                                budget_ns=spec["budgets_ns"][str(k)],
                                iterations=r["iterations"],
                                cpu_ns=r["cpu_used_at_stop_ns"],
                                stop=r["stop_reason"],
                            )
                        )
            finally:
                native_cpu_ns += native.close().get("cpu_ns", 0)
        print("REGIME159", arm, "done", flush=True)
    summary = {}
    for arm in plan:
        for k in TARGETS:
            sub = [r for r in records if r["arm"] == arm and r["target"] == k]
            reach = np.mean([r["iterations"] >= k / 2 for r in sub])
            init_only = sum(
                r["iterations"] == 0 or r["stop"] == "cpu_budget_root_minimum"
                for r in sub
            )
            its = np.asarray([r["iterations"] for r in sub])
            summary[f"{arm}_N{k}"] = dict(
                queries=len(sub),
                reach_half_share=float(reach),
                init_only=int(init_only),
                iterations_quantiles={
                    q: float(np.percentile(its, q)) for q in (1, 5, 50, 95)
                },
                pass_=bool(reach >= 0.95 and init_only == 0),
            )
    E.write(
        out / "REGIME159.json",
        dict(
            schema="origin159_regime_panel/v1",
            summary=summary,
            records=records,
            wall_seconds=time.perf_counter() - start,
            load_at_end=os.getloadavg(),
            native_cpu_seconds=native_cpu_ns / 1e9,
            producer_sha256=E.sha(__file__),
        ),
    )
    for key, s in summary.items():
        print("REGIME159", key, json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
