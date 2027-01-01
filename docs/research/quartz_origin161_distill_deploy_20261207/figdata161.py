#!/usr/bin/env python3
"""Collect the numbers drawn in the Origin161 figures into FIGDATA161.json (workstation side).

Figure 1: budget tail. Share of CPU-budgeted queries whose CPU exceeds x times the budget, for x on a fixed grid,
          for V2 and V_rm (same session, mcts_demo161) and the Origin160 C08 records (C06).
Figure 2: students. (a) typed-regret difference of LW, KS and KSW against L at the same width, widths 2-32,
          N = 32 and 128 (test roots, six-family macro, 95% intervals); (b) gap of every arm and width to L-w32,
          including L at widths 64 and 128 (C07).
Figure 3: deployment. (a) complete-CPU ratio V/V2 per family at N = 32 and 128 with the macro and its interval,
          the control ratio and kappa of widths 64/128 (C05); (b) the per-stage judgments R01-C10
          (novelty, significance, deploy level, convergence) from JUDGMENTS161.jsonl.
Figure 4: C09 diagnosis. (a) go5_cn V2-vs-V score with 1, 8 and 16 simultaneous copies of the first seed's games and
          the entry CPU / budget; (b) per lane, positions (of 32) whose maximum root visit count is tied at N = 32
          and 128, with the one-visit N-way ties marked (DIAG161_C09.json).
"""

import glob
import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin161_distill_deploy_run_20261207"
GRID = (1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ratios = {"V2": [], "V_rm": [], "O160": []}
    for f in sorted(glob.glob(str(RUN / "regime161" / "*.json"))):
        if f.endswith("REGIME161.json"):
            continue
        d = read(f)
        old = read(
            RUN.parent
            / "quartz_origin160_complete_cost_run_20261207"
            / "regime160"
            / Path(f).name
        )
        for name, m in d["models"].items():
            for arm in ("V2", "V_rm"):
                ratios[arm] += [r["cpu_ns"] / r["budget_ns"] for r in m["records"][arm]]
            ratios["O160"] += [
                r["cpu_ns"] / r["budget_ns"] for r in old["models"][name]["records"]
            ]
    fig1 = dict(
        grid=list(GRID),
        queries={k: len(v) for k, v in ratios.items()},
        share_above={
            k: [sum(x > g for x in v) / len(v) for g in GRID] for k, v in ratios.items()
        },
        count_above={
            k: [sum(x > g for x in v) for g in GRID] for k, v in ratios.items()
        },
        max_ratio={k: max(v) for k, v in ratios.items()},
    )
    fr = read(RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    fig2 = dict(
        contrasts={
            k: dict(value=v["value"], ci95=v["ci95"])
            for k, v in fr["contrasts_vs_L_same_width"].items()
        },
        gaps={
            k: dict(value=v["value"], ci95=v["ci95"])
            for k, v in fr["gaps_vs_L32"].items()
        },
        upward={
            k: dict(value=v["value"], ci95=v["ci95"])
            for k, v in fr["upward_vs_L32"].items()
        },
        lanes_below_32=fr["lanes_below_32"],
        deploy_counts=fr["deploy_counts"],
    )
    t = read(RUN / "timing161" / "TIMING161.json")
    judgments = [
        dict(json.loads(line), source="JUDGMENTS161.jsonl")
        for line in (D / "JUDGMENTS161.jsonl").read_text().splitlines()
        if line.strip()
    ]
    have = {j["stage"] for j in judgments}
    order = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
    for stage in order:  # a stage being published (C10) enters from its candidate draft
        draft = RUN / "pending_stage_drafts" / f"cand_{stage}.json"
        if stage not in have and draft.exists():
            judgments.append(
                dict(
                    read(draft)["judgment"],
                    stage=stage,
                    source="candidate draft at figure time",
                )
            )
    judgments.sort(key=lambda j: order.index(j["stage"]))
    fig3 = dict(
        bundle=t["bundle_ratio_V_over_V2"],
        control=t["control_ratio_V160_over_V161"],
        kappa=t["kappa"],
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
    )
    diag = read(RUN / "games161" / "DIAG161_C09.json")
    lanes = sorted(diag["ties"]["32"]["per_lane"])
    fig4 = dict(
        concurrency={
            k: dict(
                v2_scores=v["v2_scores"],
                v2_score_mean=v["v2_score_mean"],
                completed=v["completed"],
                entry_over_budget_median=dict(
                    V2=v["V2"]["entry_over_budget_median"],
                    V=v["V160"]["entry_over_budget_median"],
                ),
                simulations_median=dict(
                    V2=v["V2"]["simulations_median"], V=v["V160"]["simulations_median"]
                ),
            )
            for k, v in diag["concurrency"].items()
        },
        replay_beside_build=diag["replay_first"],
        main_run_go5_cn=diag["main_run_go5_cn"],
        ties=dict(
            lanes=lanes,
            positions_per_lane=32,
            tied={
                n: [diag["ties"][n]["per_lane"][l] for l in lanes]
                for n in ("32", "128")
            },
            one_visit_full={
                n: [diag["ties"][n]["one_visit_full_ties"][l] for l in lanes]
                for n in ("32", "128")
            },
            totals={
                n: {
                    k: diag["ties"][n][k]
                    for k in ("positions", "tied", "chosen_lowest_prior_in_tie")
                }
                for n in ("32", "128")
            },
            zero=diag["ties"]["zero"],
        ),
    )
    out = dict(
        schema="origin161_figure_data/v1",
        figure1=fig1,
        figure2=fig2,
        figure3=fig3,
        figure4=fig4,
        sources=dict(
            regime=str(RUN / "regime161"),
            frontier=str(RUN / "learning161/frontier161/FRONTIER161.json"),
            timing=str(RUN / "timing161/TIMING161.json"),
            judgments=str(D / "JUDGMENTS161.jsonl"),
        ),
    )
    (D / "FIGDATA161.json").write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    print("FIGDATA161", len(json.dumps(out)))


if __name__ == "__main__":
    main()
