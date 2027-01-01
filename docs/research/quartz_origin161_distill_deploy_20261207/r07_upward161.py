#!/usr/bin/env python3
"""R07 numerical check: equal-CPU break-even for widths 64 and 128 above the width-32 student.

Per lane: complete V-on iteration CPU c and forward share s at h = 32 (R01 profile); the forward cost of
width h scales as r_h = (h (256 + A + 1) + A + 1) / (32 (256 + A + 1) + A + 1), so an iteration costs
kappa_h = 1 + s (r_h - 1) times the width-32 iteration. At equal CPU the wider model runs N / kappa_h
iterations; with the Origin160 test-root regret slope b = (regret(32) - regret(128)) / ln 4 of the
early-stopped width-32 student, it must lower regret at fixed N by at least b ln kappa_h to break even.
Model bytes are 20 + 4 * parameters.
"""

import json
import math

import numpy as np

import engine161 as E

WIDTHS = (2, 4, 8, 16, 32, 64, 128)


def main():
    perf = E.read(E.RUN / "perf161" / "PERF161.json")
    summ = E.read(E.RUN / "perf161" / "PERFSUM161.json")
    frontier = E.RUN160 / "learning160" / "frontier" / "r4096"
    out = {}
    for lane in E.lanes():
        actions = E.model_identity(E.frozen_model(lane))["n_actions"]
        groups = perf["lanes"][lane]["groups"]
        share = groups.get("forward", 0.0) / sum(groups.values())
        meta = E.read(frontier / f"{lane}.json")
        arrays = np.load(frontier / f"{lane}.npz")
        regret = arrays["test__regret_typed"]  # (models, budgets, roots)
        idx = [i for i, m in enumerate(meta["models"]) if m.startswith("w32_")]
        r32, r128 = float(regret[idx, 0].mean()), float(regret[idx, 1].mean())
        slope = (r32 - r128) / math.log(4)
        row = dict(
            actions=actions,
            forward_share=share,
            c_iter_us=summ["c_iter_us_v_on"].get(lane),
            regret_w32=dict(N32=r32, N128=r128),
            slope_per_ln_N=slope,
            widths={},
        )
        for h in WIDTHS:
            r = (h * (256 + actions + 1) + actions + 1) / (
                32 * (256 + actions + 1) + actions + 1
            )
            kappa = 1 + share * (r - 1)
            row["widths"][str(h)] = dict(
                forward_ratio=r,
                iteration_cost_ratio=kappa,
                break_even_regret_gain=slope * math.log(kappa) if kappa > 1 else None,
                equal_cpu_iteration_ratio=1 / kappa,
                model_bytes=20 + 4 * E.parameter_count(h, actions),
            )
        out[lane] = row
    fam = {}
    for lane, row in out.items():
        fam.setdefault(E.family(lane), []).append(row)
    macro = {}
    for h in ("64", "128"):
        macro[h] = dict(
            iteration_cost_ratio=float(
                np.mean(
                    [
                        np.mean([r["widths"][h]["iteration_cost_ratio"] for r in rows])
                        for rows in fam.values()
                    ]
                )
            ),
            break_even_regret_gain=float(
                np.mean(
                    [
                        np.mean(
                            [r["widths"][h]["break_even_regret_gain"] for r in rows]
                        )
                        for rows in fam.values()
                    ]
                )
            ),
        )
    value = dict(
        schema="origin161_upward_widths/v1",
        lanes=out,
        family_macro=macro,
        slope_macro=float(
            np.mean(
                [np.mean([r["slope_per_ln_N"] for r in rows]) for rows in fam.values()]
            )
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "UPWARD161.json", value)
    print("UPWARD161", json.dumps(dict(macro=macro, slope=value["slope_macro"])))


if __name__ == "__main__":
    main()
