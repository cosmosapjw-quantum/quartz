#!/usr/bin/env python3
"""Collect the numbers drawn in the Origin162 figures into FIGDATA162.json (workstation side; drawn in the container).

Figure 1: tie rules. Six-family macro of rule - engine typed regret (prior, q, hybrid) on calibration roots (R02 pilot,
          frozen network) and on test roots (C06), N = 32 and 128, with 95% intervals; per-family hybrid and prior
          effects on test roots.
Figure 2: value side. Per lane and side: median raw value of the data-generating search's root and the target
          concentration (largest visit share x legal moves), 46 points, the seven lanes marked (C03); tie share and
          hybrid - engine regret on the favoured and the other side in the seven lanes (C04).
Figure 3: entry segment. Materialized buckets per lane at N = 32 and 128 (C02 panel) against the R03 model B(N+1);
          complete-CPU ratio V2 / V2+lazy per family with the macro interval (C05); 1 ns entry medians of V2 and lazy
          with 1, 8 and 16 processes (C05).
Figure 4: students and judgments. L-wh - L-w32 under the engine rule and under the hybrid, N = 32 and 128 (C07); the
          per-stage judgments R01-C10.
"""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin162_decision_rule_run_20261208"
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
SEVEN = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
)


def read(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def ci(v):
    return dict(value=v["value"], ci95=v["ci95"])


def main():
    r02 = read(D / "R02_CHECK.json")["checks"]
    fz = read(RUN / "learning162" / "FROZEN162.json")
    fig1 = dict(
        calibration={
            f"{r}_N{n}": dict(
                value=r02[f"{r}_minus_last_N{n}"][0],
                ci95=r02[f"{r}_minus_last_N{n}"][1:],
            )
            for r in ("prior", "q", "hybrid")
            for n in (32, 128)
        },
        test={
            f"{r}_N{n}": ci(fz["effects"][f"{r}_N{n}"])
            for r in ("prior", "q", "hybrid")
            for n in (32, 128)
        },
        test_families={
            f"{r}_N{n}": fz["effects"][f"{r}_N{n}"]["families"]
            for r in ("prior", "hybrid")
            for n in (32, 128)
        },
    )
    c03 = read(D / "C03_CHECK.json")["checks"]
    c04 = read(D / "C04_CHECK.json")["checks"]
    points = []
    for lane, sides in sorted(c03["value_by_side"].items()):
        for side, v in sorted(sides.items()):
            points.append(
                dict(
                    lane=lane,
                    side=int(side[-1]),
                    raw_value=v["raw_value"],
                    concentration=v["concentration"],
                    visited_share=v["visited_share"],
                    seven=lane in SEVEN,
                )
            )
    fig2 = dict(
        points=points,
        sides={k: v for k, v in c04.items() if k.startswith("seven_mean_")},
        per_lane_sides={l: c04["sides"][l] for l in SEVEN},
    )
    panel = read(D / "C02_CHECK.json")
    per = read(RUN / "identity162" / "C02_PANEL_CHECK.json")["per_lane"]
    tm = read(RUN / "timing162" / "TIMING162.json")
    c05 = read(D / "C05_CHECK.json")["checks"]
    fig3 = dict(
        buckets={l: v["buckets_mean"] for l, v in sorted(per.items())},
        model=panel["panel"]["buckets"],
        timing={
            k: dict(ratio=v["ratio"], ci95=v["ci95"], families=v["families"])
            for k, v in tm["ratios"].items()
        },
        probe=c05.get("probe"),
    )
    st = read(RUN / "learning162" / "STUDENTS162.json")
    gaps = {}
    for rule in ("last", "hybrid"):
        g = st["rules"][rule]["gaps_vs_L32"]
        up = st["rules"][rule]["upward_vs_L32"]
        for h in (2, 4, 8, 16):
            for n in (32, 128):
                gaps[f"{rule}_w{h}_N{n}"] = ci(g[f"L_w{h}_N{n}"])
        for h in (64, 128):
            for n in (32, 128):
                gaps[f"{rule}_w{h}_N{n}"] = ci(up[f"w{h}_N{n}"])
    judgments = [
        dict(json.loads(line), source="JUDGMENTS162.jsonl")
        for line in (D / "JUDGMENTS162.jsonl").read_text().splitlines()
        if line.strip()
    ]
    have = {j["stage"] for j in judgments}
    for stage in ORDER:
        draft = RUN / "pending_stage_drafts" / f"cand_{stage}.json"
        if stage not in have and draft.exists():
            judgments.append(
                dict(
                    read(draft)["judgment"],
                    stage=stage,
                    source="candidate draft at figure time",
                )
            )
    judgments.sort(key=lambda j: ORDER.index(j["stage"]))
    games = read(RUN / "games162" / "GAMES162.json") or {}
    fig4 = dict(
        gaps=gaps,
        judgments=[
            {
                k: j[k]
                for k in (
                    "stage",
                    "novelty",
                    "significance",
                    "deploy",
                    "convergence",
                    "source",
                )
            }
            for j in judgments
        ],
        games={
            k: dict(
                score=v["score"],
                ci95=v["ci95"],
                families=v["families"],
                completed=v["completed"],
                games=v["games"],
            )
            for k, v in games.items()
        },
    )
    unc = read(RUN / "learning162" / "FROZEN162_C06_uncorrected.json")
    if unc:
        fig1["test_as_published_C06"] = {
            f"{r}_N{n}": ci(unc["effects"][f"{r}_N{n}"])
            for r in ("prior", "q", "hybrid")
            for n in (32, 128)
        }
    out = dict(
        schema="origin162_figure_data/v1",
        figure1=fig1,
        figure2=fig2,
        figure3=fig3,
        figure4=fig4,
    )
    (D / "FIGDATA162.json").write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    print("FIGDATA162", len(json.dumps(out)))


if __name__ == "__main__":
    main()
