#!/usr/bin/env python3
"""Collect the numbers drawn in the Origin160 figures into FIGDATA160.json (workstation side).

Figure 1: complete per-iteration CPU ratio of package V (kappa) by family with 95% intervals, the
          R01 prediction per family and the pre-registered band; equal-CPU regret difference.
Figure 2: held-out loss against training rows for widths 2, 8, 32 under fixed 200 epochs and
          calibration early stopping (six-family macro).
Figure 3: frontier: macro typed-regret difference (width h - width 32) on test roots at N = 32 and
          N = 128 for early-stopped students at 2,048 and 4,096 rows, with Origin159 fixed-epoch values.
"""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin160_complete_cost_run_20261207"
A = RUN / "learning160" / "analysis"


def read(path):
    return json.loads(Path(path).read_text())


def main():
    timing = read(A / "TIMING160.json")
    eq = read(A / "EQUALCPU160.json")
    learning = read(A / "LEARNING160.json")
    frontier = read(RUN / "learning160" / "frontier" / "FRONTIER160.json")
    r01 = read(D / "R01_CHECK.json")
    m159 = read(
        D.parents[3]
        / "quartz_origin159_compact_search_run_20261207"
        / "learning159"
        / "ANALYSIS159.json"
    )
    fam = {}
    for lane, k in r01["kappa_package_v"].items():
        f = (
            "chess"
            if lane.startswith("chess")
            else "gomoku"
            if lane.startswith("gomoku") or lane == "rapfi15"
            else "go"
            if lane.startswith("go")
            else {
                "tictactoe": "tictactoe",
                "gravity_connect4": "connect4",
                "hex5": "hex",
            }[lane]
        )
        fam.setdefault(f, []).append(k)
    fig1 = dict(
        kappa=timing["widths_pooled"]["kappa_N128"],
        kappa_slope=timing["widths_pooled"]["kappa_slope"],
        control=timing["widths_pooled"]["control_b159_over_v_off_N128"],
        predicted_family={f: sum(v) / len(v) for f, v in fam.items()},
        predicted_macro=r01["macro_kappa_package_v"],
        band=[1.10, 1.35],
        equal_cpu={
            k: dict(
                value=v["regret_on_minus_off"]["value"],
                ci95=v["regret_on_minus_off"]["ci95"],
                iteration_ratio=v["iteration_ratio"],
            )
            for k, v in eq["panels"].items()
        },
    )
    fig2 = {}
    for w in (2, 8, 32):
        for stop in ("fixed200", "es"):
            fig2[f"w{w}_{stop}"] = [
                dict(
                    rows=r,
                    test_loss=learning["table"][f"w{w}_r{r}_{stop}"]["test_loss"],
                )
                for r in (512, 1024, 2048, 4096)
                if f"w{w}_r{r}_{stop}" in learning["table"]
            ]
    fig3 = {}
    for rows in (2048, 4096):
        for n in (32, 128):
            fig3[f"r{rows}_N{n}"] = [
                dict(
                    width=h,
                    **{
                        k: frontier["macro_delta_vs_w32"][f"r{rows}_N{n}_w{h}_test"][k]
                        for k in ("value", "ci95")
                    },
                )
                for h in (2, 4, 8, 16)
            ]
    m1 = m159["M1_equal_iterations_vs_w32_student"]
    fig3["origin159_fixed2048"] = {
        f"N{n}": [
            dict(
                width=int(w[1:]),
                value=m1[w][str(n)]["value"],
                ci95=m1[w][str(n)]["ci95"],
            )
            for w in ("w2", "w4", "w8", "w16")
        ]
        for n in (32, 128)
    }
    out = dict(
        schema="origin160_figure_data/v1",
        figure1=fig1,
        figure2=fig2,
        figure3=fig3,
        sources=dict(
            timing=str(A / "TIMING160.json"),
            equal_cpu=str(A / "EQUALCPU160.json"),
            learning=str(A / "LEARNING160.json"),
            frontier=str(RUN / "learning160/frontier/FRONTIER160.json"),
        ),
    )
    (D / "FIGDATA160.json").write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    print("FIGDATA160", len(json.dumps(out)))


if __name__ == "__main__":
    main()
