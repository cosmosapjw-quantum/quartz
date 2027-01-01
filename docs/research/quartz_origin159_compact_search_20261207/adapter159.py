#!/usr/bin/env python3
"""Origin159 evidence adapter: result files -> typed MathHarness159 events (no experiment is rerun).

Sign convention: panel gain > 0 means the candidate's construction improved the declared
estimand (lower regret, lower CPU, lower test CE, higher score). Intervals are the 95%
bootstrap intervals of the producing analysis, transformed with the gain.
"""

import glob
import json
from pathlib import Path

import harness159 as H

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"
OUT = RUN / "learning159"


def comp(path, role):
    return dict(path=str(path), sha256=H.sha(path), role=role)


def negated(row):
    lo, hi = row["ci95"]
    return dict(gain=-row["value"], lower=-hi, upper=-lo)


def event(
    namespace,
    unit,
    consumer,
    comparison,
    contract,
    workload,
    panel,
    components,
    group,
    diagnostic=False,
    status="finite_empirical_panel",
    estimand=None,
):
    if (
        panel is not None
        and panel["gain"] == panel["lower"] == panel["upper"] == 0
        and namespace != "size"
    ):
        # identical decisions on every root (e.g. a pilot that fell back to alpha = 0 trains the same model):
        # an alias null control, never performance credit (Origin158 byte-alias rule)
        diagnostic, status, comparison = (
            True,
            "diagnostic",
            comparison + " [alias null control]",
        )
    return dict(
        namespace=namespace,
        unit=unit,
        semantic_consumer=consumer,
        candidate_id=H.DIRECT_CONSUMERS.get(consumer),
        comparison=comparison,
        estimand=estimand or comparison,
        resource_contract=contract,
        workload_contract=workload,
        panel=panel,
        raw_components=components,
        diagnostic=diagnostic,
        evidence_status=status,
        correlation_group=group,
    )


def build_events():
    events = []
    analysis = OUT / "ANALYSIS159.json"
    a = H.read(analysis)
    evals = [
        comp(p, "root evaluation arrays")
        for p in sorted(glob.glob(str(OUT / "evaluation/*.npz")))
    ]
    base = [comp(analysis, "canonical analysis")] + evals
    workload = (
        "23 lanes x 256 test roots, named 2048-iteration reference, 3 training seeds"
    )
    for w in (2, 4, 8, 16):
        for n in ("32", "128"):
            events.append(
                event(
                    "decision",
                    "typed_regret_difference_vs_width32_student",
                    "student159:width",
                    f"w{w}_F minus w32_F",
                    f"equal_logical_iterations_N{n}",
                    workload,
                    negated(a["M1_equal_iterations_vs_w32_student"][f"w{w}"][n]),
                    base,
                    "width_family_students_vs_w32",
                )
            )
            events.append(
                event(
                    "decision",
                    "typed_regret_difference_vs_width32_student",
                    "student159:width",
                    f"w{w}_F minus w32_F",
                    f"equal_search_cpu_N{n}",
                    workload,
                    negated(a["M2_equal_cpu_vs_w32_student"][f"w{w}"][n]),
                    base,
                    "width_family_students_vs_w32",
                )
            )
    for key, consumer in (
        ("Fmix", "student159:Fmix"),
        ("Kpilot", "student159:Kpilot"),
        ("calgrid", "student159:calgrid"),
    ):
        for w in (8, 32):
            name = f"w{w}_{key}{w if key == 'Kpilot' else ''}_minus_F"
            for n in ("32", "128"):
                events.append(
                    event(
                        "decision",
                        "typed_regret_difference_vs_F_target",
                        consumer,
                        name,
                        f"equal_logical_iterations_N{n}",
                        workload,
                        negated(a["target_arms"][name][n]),
                        base,
                        "target_arms_shared_roots",
                    )
                )
    for n in ("32", "128"):
        events.append(
            event(
                "decision",
                "typed_regret_difference_vs_F_target",
                "student159:PJpilot",
                "w32_PJpilot_minus_PF",
                f"equal_logical_iterations_N{n}",
                workload,
                negated(a["target_arms"]["w32_PJpilot_minus_PF"][n]),
                base,
                "target_arms_shared_roots",
            )
        )
    games = sorted(glob.glob(str(OUT / "games/*.json.gz")))
    if a.get("games"):
        gcomp = [comp(analysis, "canonical analysis")] + [
            comp(p, "terminal games") for p in games
        ]
        for w in (2, 4, 8, 16):
            g = a["games"][f"w{w}_F_vs_w32_F"]
            events.append(
                event(
                    "strength",
                    "expected_score_difference",
                    "student159:width",
                    f"w{w}_F vs w32_F",
                    "native_games_N32",
                    "16 openings x 2 colours x 3 seeds per lane, 23 lanes",
                    dict(
                        gain=g["score"] - 0.5,
                        lower=g["ci95"][0] - 0.5,
                        upper=g["ci95"][1] - 0.5,
                    ),
                    gcomp,
                    "width_family_games",
                )
            )
        for key in ("w32_F_vs_frozen32", "w8_F_vs_frozen32"):
            g = a["games"][key]
            events.append(
                event(
                    "strength",
                    "expected_score_difference",
                    "diagnostic:" + key,
                    key,
                    "native_games_N32",
                    "same openings; different training data and recipe",
                    dict(
                        gain=g["score"] - 0.5,
                        lower=g["ci95"][0] - 0.5,
                        upper=g["ci95"][1] - 0.5,
                    ),
                    gcomp,
                    "students_vs_inherited",
                    diagnostic=True,
                    status="diagnostic",
                )
            )
    check6 = D / "C06_CHECK.json"
    if check6.exists():
        size = H.read(check6)["size_macro"]
        for w in (2, 4, 8, 16):
            ratio = (
                size[f"w{w}"]["family_macro_bytes"] / size["w32"]["family_macro_bytes"]
            )
            events.append(
                event(
                    "size",
                    "byte_ratio_vs_width32",
                    "student159:width",
                    f"w{w} bytes / w32 bytes",
                    "exact_file_bytes",
                    "family macro over 23 lanes",
                    dict(gain=1 - ratio, lower=1 - ratio, upper=1 - ratio),
                    [comp(check6, "training receipts summary")],
                    "width_family_sizes",
                    diagnostic=True,
                    status="exact_property",
                )
            )
    head = RUN / "head159/HEAD_ANALYSIS159.json"
    if head.exists():
        h = H.read(head)
        hcomp = [
            comp(head, "head analysis"),
            comp(RUN / "head159/FIXED_PANEL159.json", "fixed panel receipts"),
            comp(RUN / "head159/CPU_PANEL159.json", "cpu panel receipts"),
        ]
        for mode, contract in (
            ("fixed", "head_fixed96"),
            ("cpu", "head_cpu_threshold"),
        ):
            rows = {(c["candidate"], c["baseline"]): c for c in h["comparisons"][mode]}
            for cand, basel, consumer in (
                ("cv_credit1.dense", "uniform4.dense", "head159:cv_credit1"),
                ("uniform4.union", "uniform4.dense", "head159:union"),
                ("cv_credit1.union", "cv_credit1.dense", "head159:union"),
            ):
                c = rows.get((cand, basel))
                if c is None:
                    continue
                cs, cg = c["cpu_saving"], c["test_ce_gain"]
                events.append(
                    event(
                        "cost",
                        "dimensionless_relative_cpu_saving",
                        consumer,
                        f"{cand} vs {basel}",
                        contract,
                        "69 Origin158 head inputs x 3 windows",
                        dict(
                            gain=cs["value"], lower=cs["ci95"][0], upper=cs["ci95"][1]
                        ),
                        hcomp,
                        "head_panels",
                    )
                )
                events.append(
                    event(
                        "learning",
                        "nats_per_root",
                        consumer,
                        f"{cand} vs {basel}",
                        contract,
                        "69 Origin158 head inputs x 3 windows",
                        dict(
                            gain=cg["value"], lower=cg["ci95"][0], upper=cg["ci95"][1]
                        ),
                        hcomp,
                        "head_panels",
                    )
                )
    kernel = RUN / "timing159/kernel/TIMING159.json"
    if kernel.exists():
        k = H.read(kernel)["macro"]["log_ratio_slope"]["transposed159"]
        events.append(
            event(
                "cost",
                "relative_iteration_cpu_saving",
                "kernel159:transposed",
                "transposed159 vs binary157",
                "same_decisions_fixed_N",
                "23 lanes x 16 roots x 10 budgets x 3 repeats, interleaved",
                dict(
                    gain=1 - k["ratio"], lower=1 - k["ci95"][1], upper=1 - k["ci95"][0]
                ),
                [
                    comp(kernel, "interleaved kernel timing"),
                    comp(RUN / "timing159/kernel/TIMING159_raw.npz", "raw timing"),
                ],
                "kernel_timing",
            )
        )
    regime = RUN / "regime159/REGIME159.json"
    if regime.exists():
        r = H.read(regime)["summary"]
        for key, s in sorted(r.items()):
            events.append(
                event(
                    "stopping",
                    "regime_reach_half_fraction",
                    "regime159:schedule",
                    key,
                    "regime_cpu_panel",
                    "23 lanes x 64 held-out roots",
                    dict(
                        gain=s["reach_half_share"] - 0.95,
                        lower=s["reach_half_share"] - 0.95,
                        upper=s["reach_half_share"] - 0.95,
                    ),
                    [comp(regime, "regime panel")],
                    "regime_panel",
                    diagnostic=True,
                    status="numerically_checked",
                )
            )
    return events


if __name__ == "__main__":
    print(
        json.dumps(
            [
                dict(
                    c=e["semantic_consumer"],
                    k=e["resource_contract"],
                    g=e["panel"]["gain"],
                )
                for e in build_events()
            ],
            indent=0,
        )[:3000]
    )
