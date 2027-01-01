#!/usr/bin/env python3
"""Build MathHarness164 events from Origin164 raw analysis and verification files (C10).

Panels are signed so positive gain favours the candidate:
  - minus a typed-regret difference (repaired - frozen; hybrid - last; eb - last)
  - complete-CPU saving 1 - 1/ratio (reuse164 vs V2 at N=32, N=128)
  - paired reduction in budgeted queries > 1.5x (V2 minus V5)
  - game score rate minus 0.5 (low-load equal-CPU panels, including SmallNN CLS impact)
All diagnostic counts, G5d audit, gate levels, fan-out/parity diagnostics, CLS static metrics,
and segregated 8-engine external diagnostics are marked diagnostic=True (zero empirical credit).
"""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

import common164 as C
import engine164 as E

RUN = C.RUN
B = 2000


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


def neg(m):
    return dict(gain=-m["value"], lower=-m["ci95"][1], upper=-m["ci95"][0])


def tail_panel():
    """Paired share of budgeted queries > 1.5x, V2 minus V5; bootstrap over (lane, root) clusters."""
    diffs, clusters = [], []
    for f in sorted(glob.glob(str(RUN / "regime164" / "*.json"))):
        if f.endswith("REGIME164.json"):
            continue
        d = C.read(f)
        for _, m in sorted(d["models"].items()):
            for a, b in zip(m["records"]["V2"], m["records"]["V5"]):
                diffs.append(
                    float(a["cpu_ns"] > 1.5 * a["budget_ns"])
                    - float(b["cpu_ns"] > 1.5 * b["budget_ns"])
                )
                clusters.append(f"{d['lane']}:{a['root']}")
    diffs = np.asarray(diffs)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=diffs, minlength=len(ids))
    counts = np.bincount(inv, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(b"origin164:adapter:tail").digest()[:8], "little")
    )
    draws = rng.integers(0, len(ids), size=(B, len(ids)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(
        gain=float(diffs.mean()),
        lower=float(np.percentile(boot, 2.5)),
        upper=float(np.percentile(boot, 97.5)),
    )


def build_events():
    events = []

    # R01: 15-lane unrepaired saturation & symmetry-breaking diagnosis (diagnostic)
    events.append(
        ev(
            "learning",
            "unrepaired_parity_saturation_diag",
            "diag:unrepaired_parity_saturation",
            "N164-R01",
            "15-lane unrepaired parity saturation & Omok/Renju Z2-breaking forbidden-move audit",
            "gomoku15_omok m0=-1.000 (100% sat), renju m0=-0.981 (96.1% sat); 384/415 Z2-broken rows",
            "calibration_and_train_rows",
            "15 unrepaired lanes + 8 REPAIR8_164 symmetry checks",
            None,
            comp(
                [
                    RUN / "probe164/UNREPAIRED_DIAG164.json",
                    RUN / "probe164/SYMMETRY_CHECK164.json",
                ],
                "R01/R02 diagnostic probes",
            ),
            True,
            "diagnostic",
            "unrepaired_diag",
        )
    )

    # R02 / C06: REPAIR16 regret vs frozen on Origin159 frozen references + fan-out/parity diagnostic
    ev_sum = C.read(RUN / "learning164/EVAL164_SUMMARY.json")
    ecomp = comp(
        glob.glob(str(RUN / "learning164/eval164/*.npz")),
        "post-repair 23-lane 5-rule evaluation arrays",
    )
    for n in (32, 128):
        events.append(
            ev(
                "decision",
                "typed_regret_difference_repaired_vs_frozen",
                "repair164:regret_vs_frozen",
                "N164-R02",
                f"repaired16_23 hybrid minus frozen hybrid on Origin159 frozen references (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, hidden-32",
                neg(ev_sum["repair_macro"][f"N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )
    events.append(
        ev(
            "learning",
            "fanout_share_repaired_N32",
            "repair164:fanout_and_parity_N32",
            "N164-R02",
            "held-out test fan-out and parity |v| across REPAIR8_164 after symmetry-masked GPU repair",
            "max_fanout_164=0.1406 (<0.25), max_fanout_16=0.1602, max_abs_parity_v=0.0599 (<0.20)",
            "equal_logical_iterations_N32",
            "8 repaired lanes x 256 test roots",
            None,
            comp(
                [RUN / "learning164/EVAL164_SUMMARY.json", C.D / "C04_CHECK.json"],
                "repair fan-out and parity summary",
            ),
            True,
            "diagnostic",
            "repair_eval",
        )
    )

    # R03 / C05: capped 32 MiB/thread reuse164 complete CPU, V5 diagnostic, G5d server audit, G4 budget tail
    tm = C.read(RUN / "timing164/TIMING164.json")["ratios"]
    tcomp = comp(glob.glob(str(RUN / "timing164/*.npz")), "paired 6-arm timing arrays")
    for n in (32, 128):
        r = tm[f"reuse_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_reuse_vs_V2",
                "reuse164:complete_cost",
                "N164-R03",
                f"mcts_demo164 V2 vs V2 + capped 32 MiB/thread cross-TypeId TtPool164 (N={n})",
                f"1 - 1/ratio at N = {n} (six-family macro)",
                f"same_decisions_fixed_N{n}",
                "23 lanes x 64 test roots x 3 repeats, frozen hidden-32",
                dict(
                    gain=1.0 - 1.0 / r["ratio"],
                    lower=1.0 - 1.0 / r["ci95"][0],
                    upper=1.0 - 1.0 / r["ci95"][1],
                ),
                tcomp,
                False,
                "finite_empirical_panel",
                "timing_panel",
            )
        )
        v5 = tm[f"v5_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_v5_vs_V2",
                "v5:complete_cost",
                "N164-R03",
                f"mcts_demo163 V2 vs mcts_demo164 V5 (N={n}, diagnostic bundle ablation inside timing panel)",
                f"1 - 1/ratio at N = {n} (diagnostic)",
                f"same_decisions_fixed_N{n}",
                "23 lanes x 64 test roots x 3 repeats, frozen hidden-32",
                dict(
                    gain=1.0 - 1.0 / v5["ratio"],
                    lower=1.0 - 1.0 / v5["ci95"][0],
                    upper=1.0 - 1.0 / v5["ci95"][1],
                ),
                tcomp,
                True,
                "diagnostic",
                "timing_panel",
            )
        )
    events.append(
        ev(
            "cost",
            "server_lifecycle_g5d_audit",
            "reuse164:server_g5d",
            "N164-R03",
            "4,600-query interleaved 23-lane (6-TypeId) long-session server audit + rollback0 control",
            "max_pool=31.968 MiB <= 32 MiB, RSS drift=+1.02 MiB <= 16 MiB, rb0=0 B, atexit live=0 B",
            "server_lifecycle_4600_queries",
            "200 rounds x 23 lanes (6 move TypeIds)",
            None,
            comp(
                [RUN / "timing164/TT_SERVER_AUDIT164.json", C.D / "C05_CHECK.json"],
                "G5d server audit",
            ),
            True,
            "diagnostic",
            "timing_panel",
        )
    )
    rcomp = comp(
        [
            f
            for f in glob.glob(str(RUN / "regime164/*.json"))
            if not f.endswith("REGIME164.json")
        ],
        "G4 regime records",
    )
    events.append(
        ev(
            "regime",
            "overshoot_share_reduction_over_1_5",
            "reuse164:budget_tail",
            "N164-R03",
            "V2 (mcts_demo163) minus V5 (mcts_demo164) budgeted queries > 1.5x",
            "paired share above 1.5x budget, V2 minus V5 (pooled over 8,832 queries; V5=0/8832)",
            "origin160_C08_budgets",
            "23 lanes x 2 models x 64 test roots x 3 targets",
            tail_panel(),
            rcomp,
            False,
            "finite_empirical_panel",
            "regime_panel",
        )
    )

    # R04 / C06: universal hybrid and Empirical-Bayes striatal precision rule eb on repaired16_23
    for n in (32, 128):
        events.append(
            ev(
                "decision",
                "typed_regret_difference_rule_minus_last",
                "rule:hybrid_repaired16",
                "N164-R04",
                f"repaired16_23 hybrid minus override-corrected engine move (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, repaired16_23",
                neg(ev_sum["rules_repaired16_23"][f"hybrid_vs_last_N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )
        events.append(
            ev(
                "decision",
                "typed_regret_difference_eb_minus_last",
                "rule:eb_repaired16",
                "N164-R04",
                f"repaired16_23 universal eb (kappa0=1.0, c_prior=0.02) minus override-corrected engine move (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, repaired16_23",
                neg(ev_sum["rules_repaired16_23"][f"eb_vs_last_N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )

    # R05 / C07: CLS small-NN training impact held-out diagnostic
    events.append(
        ev(
            "learning",
            "cls_small_nn_impact_diag",
            "cls:small_nn_w8_w16_eval",
            "N164-R05",
            "144-model GPU CLS small-NN (w8/w16) held-out test policy CE, parity bias, and N=32 fan-out",
            "w8 bias 0.462->0.025 (18.4x), fo 0.229->0.025 (9.2x); w16 bias 0.482->0.035 (13.7x), fo 0.200->0.022 (8.9x)",
            "cls_small_nn_heldout_test",
            "8 REPAIR8_164 lanes x 2 widths x 3 regimes x 256 test roots",
            None,
            comp(
                [RUN / "learning164/IMPACT_EVAL164.json", C.D / "C07_CHECK.json"],
                "CLS small-NN evaluation",
            ),
            True,
            "diagnostic",
            "cls_impact",
        )
    )

    # R06 / C06 & C09: strictly segregated 8-engine external diagnostic
    events.append(
        ev(
            "learning",
            "hetero_external_8engine_diag",
            "external:hetero_8engine_segregated",
            "N164-R06",
            "segregated 8-engine / 6-family external probe and matched-opening terminal matches (diagnostic_only=True)",
            "probe +0.0044 rep / +0.0056 all (NN7_X1 3.12x mass, 4x top1); games 0.231->0.302 (+0.071, NN7 0.083->0.583)",
            "segregated_external_engines",
            "8 engines across all 6 families (never mixed into G1-G7)",
            None,
            comp(
                [
                    RUN / "external164/HETERO_PROBE164.json",
                    RUN / "external164/HETERO_GAMES164.json",
                ],
                "segregated external diagnostics",
            ),
            True,
            "diagnostic",
            "external_segregated",
        )
    )

    # R07 / C02, C05, C06, C07, C08: exact identity & Holm B=20,000 stability (diagnostic)
    events.append(
        ev(
            "decision",
            "identity_mismatches",
            "identity:panels_and_E4_c08",
            "N164-R07",
            "C02 I1-I8 + cap4, C05 timing, C06 lineage (23,808), C07 E4 (1,165,824), C08 bit-identical build + 863 tests",
            "exact zero mismatches and bit-identical git archive HEAD rebuild",
            "fixed_logical_diagnostic",
            "all 23 lanes",
            None,
            comp(
                [
                    C.D / "C02_CHECK.json",
                    C.D / "C05_CHECK.json",
                    C.D / "C06_CHECK.json",
                    C.D / "C07_CHECK.json",
                    C.D / "C08_CHECK.json",
                ],
                "identity and clean-build checks",
            ),
            True,
            "exact_property",
            "identity",
        )
    )
    events.append(
        ev(
            "selection",
            "bootstrap_seed_width_flip_rate",
            "selection:holm_20k_stability164",
            "N164-R07",
            "32-seed Holm step-down stability at B=20,000 (origin164 seed namespace, delta=0.010)",
            "hybrid flip rate 0.00000 (23/23 exact); last 0.00272 (23/23 >=90%)",
            "holm_calibration_to_test_20k",
            "23 lanes x 32 replicate seeds",
            None,
            comp(
                [RUN / "learning164/SELECTION164.json", C.D / "C07_CHECK.json"],
                "selection stability",
            ),
            True,
            "diagnostic",
            "selection",
        )
    )

    # R08 / C08-C09: gate levels (diagnostic) and low-load equal-CPU game panels (empirical)
    deploy = RUN / "deploy164/DEPLOY164.json"
    events.append(
        ev(
            "deploy",
            "gate_level",
            "gate:deploy_level164",
            "N164-R08",
            "R08 G1-G7 + G5d monotonic gate (C08 -> C09)",
            "reuse164=D3, V2eb_rep16=D3; V2hybrid_rep16=D1(G6:hex5), V4/V5_rep16=D1(G6:go9_cn,go13_cn)",
            "gate164_thresholds",
            "C02-C09 evidence",
            None,
            comp(
                [deploy, C.D / "C08_CHECK.json", C.D / "C09_CHECK.json"],
                "deployment gate verdicts",
            ),
            True,
            "diagnostic",
            "gate",
        )
    )
    games = C.read(RUN / "games164/GAMES164.json")["panels"]
    gcomp = comp(
        [RUN / "games164" / f"{l}.json.gz" for l in E.lanes()], "low-load game records"
    )
    for pkey, consumer, cid, resource in (
        (
            "V4_rep16_vs_V2_frozen32_23",
            "games:V4_rep16_vs_V2_frozen32_23",
            "N164-R08",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V4_rep16_vs_V2_frozen32_repair8_164",
            "games:V4_rep16_vs_V2_frozen32_repair8_164",
            "N164-R02",
            "low_load_equal_cpu_games_repair8_164",
        ),
        (
            "V2hybrid_rep16_vs_V2_rep16_23",
            "games:V2hybrid_rep16_vs_V2_rep16_23",
            "N164-R07",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V2eb_rep16_vs_V2_rep16_23",
            "games:V2eb_rep16_vs_V2_rep16_23",
            "N164-R04",
            "low_load_equal_cpu_games_23",
        ),
        (
            "SmallNN_evb_vs_frozen_w8",
            "games:SmallNN_evb_vs_frozen_w8",
            "N164-R05",
            "low_load_equal_cpu_games_smallnn_w8",
        ),
        (
            "SmallNN_evb_vs_frozen_w16",
            "games:SmallNN_evb_vs_frozen_w16",
            "N164-R05",
            "low_load_equal_cpu_games_smallnn_w16",
        ),
    ):
        g = games[pkey]
        events.append(
            ev(
                "strength",
                "score_rate",
                consumer,
                cid,
                pkey,
                "score rate minus 0.5 (low-load equal-CPU games)",
                resource,
                "lanes x openings x 2 colours x 3 seeds",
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
        "EVENTS164",
        len(out),
        json.dumps(
            [
                dict(u=e["unit"], c=e["candidate_id"], d=e["diagnostic"], p=e["panel"])
                for e in out
            ]
        )[:2500],
    )
