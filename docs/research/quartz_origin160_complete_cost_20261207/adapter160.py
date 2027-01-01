#!/usr/bin/env python3
"""Build the MathHarness160 events from the Origin160 analysis files (R09 contexts).

Panels are signed so that a positive gain favours the candidate: CPU saving 1 - 1/kappa, minus a
regret difference, score minus one half, minus the excess full-schedule loss of a truncated
selection. Exact counts and pass shares are diagnostic (no credit). Raw components are the files
the numbers were computed from, with their SHA-256.
"""

import glob
import hashlib
import json
from pathlib import Path

import common160 as C

OUT = C.RUN / "learning160"
A = OUT / "analysis"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comp(paths, role):
    return [dict(path=str(p), sha256=sha(p), role=role) for p in sorted(paths)]


def ev(
    namespace,
    unit,
    consumer,
    cid,
    comparison,
    estimand,
    resource,
    workload,
    panel,
    components,
    diagnostic,
    status,
    group,
):
    return dict(
        namespace=namespace,
        unit=unit,
        semantic_consumer=consumer,
        candidate_id=cid,
        comparison=comparison,
        estimand=estimand,
        resource_contract=resource,
        workload_contract=workload,
        panel=panel,
        raw_components=components,
        diagnostic=diagnostic,
        evidence_status=status,
        correlation_group=group,
    )


def build_events():
    events = []
    timing = C.read(A / "TIMING160.json")
    tcomp = comp(
        glob.glob(str(C.RUN / "timing160/timing/*.npz")), "paired timing arrays"
    ) + comp([C.RUN / "identity160/IDENTITY160.json"], "identity panel summary")
    k = timing["widths_pooled"]["kappa_N128"]
    events.append(
        ev(
            "cost",
            "complete_iteration_cpu_saving",
            "packageV:complete_cost",
            "N160-R02",
            "mcts_demo160 V on vs V off",
            "1 - 1/kappa at N = 128 (six-family macro)",
            "same_decisions_fixed_N128",
            "23 lanes x 64 test roots x widths {2,32} x 3 repeats",
            dict(
                gain=1 - 1 / k["ratio"],
                lower=1 - 1 / k["ci95"][0],
                upper=1 - 1 / k["ci95"][1],
            ),
            tcomp,
            False,
            "finite_empirical_panel",
            "package_V",
        )
    )
    events.append(
        ev(
            "cost",
            "clock_reads_per_search",
            "deadline:clock_reads",
            "N160-R03",
            "deadline vs per-simulation polling",
            "clock reads per fixed-logical search (2 vs N + 1)",
            "fixed_logical_diagnostic",
            "identity panel",
            None,
            comp([C.RUN / "identity160/IDENTITY160.json"], "identity panel summary"),
            True,
            "exact_property",
            "package_V",
        )
    )
    eq = C.read(A / "EQUALCPU160.json")
    eqcomp = comp(
        glob.glob(str(C.RUN / "timing160/equalcpu/*.json")), "equal-CPU records"
    )
    for key, v in sorted(eq["panels"].items()):
        r = v["regret_on_minus_off"]
        events.append(
            ev(
                "decision",
                "typed_regret_difference_V_on_minus_off",
                "packageV:equal_cpu_decisions",
                "N160-R01",
                f"V on minus V off, {key}",
                "minus typed regret difference at equal CPU",
                "equal_search_cpu",
                "23 lanes x 128 test roots",
                dict(gain=-r["value"], lower=-r["ci95"][1], upper=-r["ci95"][0]),
                eqcomp,
                False,
                "finite_empirical_panel",
                "package_V",
            )
        )
    fr = C.read(OUT / "frontier/FRONTIER160.json")
    frcomp = comp(glob.glob(str(OUT / "frontier/r*/*.npz")), "frontier regret arrays")
    events.append(
        ev(
            "selection",
            "heldout_validation_pass_share",
            "frontier:heldout_selection",
            "N160-R04",
            "fixed-sequence per-lane selection, calibration to test",
            "validated share among lanes selecting width < 32",
            "fixed_sequence_calibration_to_test",
            "23 lanes",
            None,
            frcomp,
            True,
            "diagnostic",
            "width_family",
        )
    )
    learning = C.read(A / "LEARNING160.json")
    lcomp = comp(
        glob.glob(str(OUT / "models/*/rows*/TRAIN160.json")), "training receipts"
    )
    per_lane = []
    for lane in sorted(
        {
            Path(p).parts[-3]
            for p in glob.glob(str(OUT / "models/*/rows4096/TRAIN160.json"))
        }
    ):
        m = C.read(OUT / "models" / lane / "rows4096" / "TRAIN160.json")["models"]
        f = lambda w, s: (
            sum(
                m[f"w{w}_F_r4096_{s}_s{seed}"]["metrics"]["test"]["loss"]
                for seed in (1595101, 1595103, 1595107)
            )
            / 3
        )
        # registered unit (R09): held-out loss of width 32 minus width 2, both early stopped, 4,096 rows;
        # signed as width 2 minus width 32 so that a positive gain favours the R05 design (C10 correction:
        # the first draft measured the early-stopping gain of width 32, a different estimand)
        per_lane.append((lane, f(2, "es") - f(32, "es")))
    gains = sorted(g for _, g in per_lane)
    mean = sum(gains) / len(gains)
    events.append(
        ev(
            "learning",
            "heldout_loss_difference_w32_minus_w2",
            "learning:early_stop_rows",
            "N160-R05",
            "width 2 minus width 32, both early stopped, 4,096 rows",
            "minus (held-out loss of width 32 minus width 2), lane mean; interval = lane range",
            "rows4096_early_stopped",
            "23 lanes x 3 seeds",
            dict(gain=mean, lower=gains[0], upper=gains[-1]),
            lcomp,
            False,
            "finite_empirical_panel",
            "width_family",
        )
    )
    sel = learning["selector_per_lane"]
    excess = [
        v["full_loss_at_selected"] - v["full_loss_min"]
        for d in sel.values()
        for v in d.values()
    ]
    scomp = comp(glob.glob(str(OUT / "selector/*.json")), "truncated selector receipts")
    events.append(
        ev(
            "learning",
            "selector_argmin_agreement",
            "selector:truncated_grid",
            "N160-R06",
            "truncated grid argmin vs full-schedule argmin",
            "minus excess full-schedule calibration loss",
            "truncated_T10_T25",
            "23 lanes x widths {8,32} x T in {10%,25%}",
            dict(
                gain=-sum(excess) / len(excess), lower=-max(excess), upper=-min(excess)
            ),
            scomp,
            False,
            "finite_empirical_panel",
            "width_family",
        )
    )
    events.append(
        ev(
            "cost",
            "paid_gpu_seconds_ratio_vs_full_grid",
            "selector:truncated_grid",
            "N160-R06",
            "truncated selector steps vs full grid steps",
            "paid steps 0.10 + 0.25 of one full grid",
            "teacher_selection",
            "design ratio",
            None,
            scomp,
            True,
            "exact_property",
            "width_family",
        )
    )
    temp = C.read(A / "TEMPERATURE160.json")
    tcomp2 = comp(glob.glob(str(OUT / "temperature/*/*.npz")), "temperature panels")
    for key, r in sorted(temp["regret_difference_tauhat_minus_tau1"].items()):
        if key.endswith("_N8"):
            events.append(
                ev(
                    "decision",
                    "typed_regret_difference_vs_tau1",
                    "temperature:low_budget",
                    "N160-R07",
                    f"tau_hat minus tau = 1, {key}",
                    "minus typed regret difference (test roots)",
                    "equal_logical_iterations_N8",
                    "23 lanes x 256 test roots x 3 seeds",
                    dict(gain=-r["value"], lower=-r["ci95"][1], upper=-r["ci95"][0]),
                    tcomp2,
                    False,
                    "finite_empirical_panel",
                    "width_family",
                )
            )
    reg = C.read(A / "REGIME160.json")
    rcomp = comp(glob.glob(str(C.RUN / "regime160/*.json")), "regime records")
    for unit in ("reach_half_share", "overshoot_ratio_q99"):
        events.append(
            ev(
                "regime",
                unit,
                "regime:root_minimum",
                "N160-R08",
                "root-minimum contract panel",
                unit.replace("_", " "),
                "root_minimum_jitter_q90",
                "23 lanes x 64 test roots x 3 targets x 2 models",
                None,
                rcomp,
                True,
                "diagnostic",
                "regime",
            )
        )
    games = C.read(A / "GAMES160.json")
    gcomp = comp(glob.glob(str(C.RUN / "games160/*.json.gz")), "game records")
    for key, consumer, cid in (
        ("V_on_vs_V_off", "games:V_on_vs_V_off", "N160-R01"),
        ("frontier_vs_w32", "games:frontier_vs_w32", "N160-R04"),
    ):
        g = games[key]
        events.append(
            ev(
                "strength",
                "score_rate",
                consumer,
                cid,
                key,
                "score rate minus one half (six-family macro)",
                "equal_search_cpu_games",
                "23 lanes x 16 openings x 2 colours x 3 seeds",
                dict(
                    gain=g["score"] - 0.5,
                    lower=g["ci95"][0] - 0.5,
                    upper=g["ci95"][1] - 0.5,
                ),
                gcomp,
                False,
                "finite_empirical_panel",
                "games",
            )
        )
    return events


if __name__ == "__main__":
    out = build_events()
    print(
        "EVENTS160",
        len(out),
        json.dumps([dict(u=e["unit"], c=e["candidate_id"], p=e["panel"]) for e in out])[
            :3000
        ],
    )
