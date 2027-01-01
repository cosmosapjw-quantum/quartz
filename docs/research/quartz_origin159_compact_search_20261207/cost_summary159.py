#!/usr/bin/env python3
"""Summarise the Origin159 cost probes: kernel CPU saving and evaluator share per lane/family."""

import json
import statistics
import sys
from pathlib import Path

RUN = (
    Path(__file__).resolve().parents[3].parent
    / "quartz_origin159_compact_search_run_20261207"
)
BASE = RUN / "cost_probe159"
FAMILY = lambda lane: (
    "chess"
    if lane.startswith("chess")
    else "gomoku"
    if lane.startswith("gomoku") or lane == "rapfi15"
    else "go"
    if lane.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[lane]
)


def load(label):
    path = BASE / label / "COST_PROBE159.json"
    return json.loads(path.read_text())["lanes"] if path.exists() else None


def macro(values):
    """Six-family macro mean: average within family, then across families."""
    by = {}
    for lane, value in values.items():
        by.setdefault(FAMILY(lane), []).append(value)
    families = {k: statistics.fmean(v) for k, v in by.items()}
    return statistics.fmean(families.values()), families


def main(extra=()):
    b157, ref, tra = load("binary157"), load("reference159"), load("transposed159")
    refp, trap = load("reference159_profile"), load("transposed159_profile")
    rows = {}
    for lane in ref:
        row = dict(
            c_iter_us=dict(
                binary157=b157[lane]["c_iter_ns"] / 1e3,
                reference159=ref[lane]["c_iter_ns"] / 1e3,
                transposed159=tra[lane]["c_iter_ns"] / 1e3,
            ),
            nnz=ref[lane]["nnz_mean"],
            legal=ref[lane]["legal_mean"],
            whole_probe_cpu_ratio_transposed_over_reference=tra[lane][
                "search_cpu_ns_total"
            ]
            / ref[lane]["search_cpu_ns_total"],
            whole_probe_cpu_ratio_reference159_over_binary157=ref[lane][
                "search_cpu_ns_total"
            ]
            / b157[lane]["search_cpu_ns_total"],
        )
        row["c_iter_saving"] = (
            1 - row["c_iter_us"]["transposed159"] / row["c_iter_us"]["reference159"]
        )
        row["whole_probe_cpu_saving"] = (
            1 - row["whole_probe_cpu_ratio_transposed_over_reference"]
        )
        if refp and trap:
            for name, source in (("reference", refp), ("transposed", trap)):
                row[f"evaluator_share_{name}"] = source[lane][
                    "evaluator_share_of_search_cpu"
                ]
                row[f"feature_ns_{name}"] = source[lane]["feature_ns_per_call"]
                row[f"forward_ns_{name}"] = source[lane]["forward_ns_per_call"]
            row["forward_speedup"] = (
                row["forward_ns_reference"] / row["forward_ns_transposed"]
            )
        rows[lane] = row
    summary = dict(schema="origin159_cost_summary/v1", lanes=rows)
    for key in (
        "c_iter_saving",
        "whole_probe_cpu_saving",
        "evaluator_share_reference",
        "evaluator_share_transposed",
        "forward_speedup",
    ):
        if all(key in r for r in rows.values()):
            value, families = macro({lane: r[key] for lane, r in rows.items()})
            summary[key + "_macro"] = dict(
                six_family_macro=value,
                families=families,
                lane_min=min(r[key] for r in rows.values()),
                lane_max=max(r[key] for r in rows.values()),
            )
    for label in extra:
        other = load(label)
        if other:
            ratios = {
                lane: other[lane]["c_iter_ns"] / tra[lane]["c_iter_ns"]
                for lane in other
            }
            value, families = macro(ratios)
            summary.setdefault("width_c_iter_ratio_vs_transposed32", {})[label] = dict(
                lanes=ratios, six_family_macro=value, families=families
            )
    (BASE / "COST_SUMMARY159.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(
        f"{'lane':16s} {'c157':>7s} {'cref':>7s} {'ctra':>7s} {'save%':>6s} {'whole%':>6s} {'s_ref':>6s} {'s_tra':>6s} {'fwd_r':>7s} {'fwd_t':>7s} {'feat':>6s}"
    )
    for lane, r in rows.items():
        c = r["c_iter_us"]
        print(
            f"{lane:16s} {c['binary157']:7.2f} {c['reference159']:7.2f} {c['transposed159']:7.2f} {100 * r['c_iter_saving']:6.1f} "
            f"{100 * r['whole_probe_cpu_saving']:6.1f} {r.get('evaluator_share_reference', float('nan')):6.3f} "
            f"{r.get('evaluator_share_transposed', float('nan')):6.3f} {r.get('forward_ns_reference', float('nan')):7.0f} "
            f"{r.get('forward_ns_transposed', float('nan')):7.0f} {r.get('feature_ns_reference', float('nan')):6.0f}"
        )
    for key in (
        "c_iter_saving_macro",
        "whole_probe_cpu_saving_macro",
        "evaluator_share_reference_macro",
        "evaluator_share_transposed_macro",
        "forward_speedup_macro",
    ):
        if key in summary:
            print(
                key,
                round(summary[key]["six_family_macro"], 4),
                {k: round(v, 4) for k, v in summary[key]["families"].items()},
            )
    for label, value in summary.get("width_c_iter_ratio_vs_transposed32", {}).items():
        print(
            label,
            round(value["six_family_macro"], 4),
            {k: round(v, 4) for k, v in value["families"].items()},
        )


if __name__ == "__main__":
    main(sys.argv[1:])
