#!/usr/bin/env python3
"""Build MathHarness165 events from Origin165 raw analysis and verification files (C10).

Panels are signed so positive gain favours the candidate:
  - minus a typed-regret difference (repaired - frozen; eb - last; ab-initio Gen3 - Gen0)
  - complete-CPU saving 1 - 1/ratio (reuse165 vs V2 at N=32, N=128)
  - paired reduction in budgeted queries > 1.5x (V2 minus V5_eb)
  - game score rate minus 0.5 (low-load equal-CPU panels: 23-lane, CN2, AbInitio w8/w16, CLS go9_cn)
All diagnostic counts, G5d audit, gate levels, fan-out/parity diagnostics, roofline velocity,
I9 audit, own-evaluator diagnostics, and segregated 8-engine external diagnostics are marked
diagnostic=True (zero empirical credit).
"""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

import common165 as C
import engine165 as E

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
    """Paired share of budgeted queries > 1.5x, V2 minus V5_eb; bootstrap over (lane, root) clusters."""
    diffs, clusters = [], []
    for f in sorted(glob.glob(str(RUN / "regime165" / "*.json"))):
        if f.endswith("REGIME165.json"):
            continue
        d = C.read(f)
        for _, m in sorted(d["models"].items()):
            for a, b in zip(m["records"]["V2"], m["records"]["V5_eb"]):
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
        int.from_bytes(hashlib.sha256(b"origin165:adapter:tail").digest()[:8], "little")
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

    # R01: Chinese-Go komi=7.5 asymmetry & Z2 color-flip diagnosis (diagnostic)
    events.append(
        ev(
            "learning",
            "chinese_go_d4_komi_diag",
            "diag:chinese_go_d4_komi",
            "N165-R01",
            "Chinese-rules Go (go9_cn, go13_cn) komi=7.5 Z2-breaking pass-amplification audit",
            "go9_cn White 0.261 vs Black 0.468 (2.12x pass); go13_cn 6.59% midgame top-1 pass",
            "calibration_and_game_audit",
            "go9_cn and go13_cn Origin164 traces",
            None,
            comp(
                [
                    RUN / "theory165/CHINESE_KOMI_DIAG165.json",
                    RUN / "theory165/PASS_BARRIER_MODEL165.json",
                ],
                "R01/R02 diagnostic probes",
            ),
            True,
            "diagnostic",
            "cn_komi_diag",
        )
    )

    # R02 / C06: REPAIR16_165 regret vs frozen on Origin159 frozen references + CN2 D4/STN diagnostic
    ev_sum = C.read(RUN / "learning165/EVAL165_SUMMARY.json")
    ecomp = comp(
        glob.glob(str(RUN / "learning165/eval165/*.npz")),
        "post-repair 23-lane 5-rule evaluation arrays",
    )
    for n in (32, 128):
        events.append(
            ev(
                "decision",
                "typed_regret_difference_repaired_vs_frozen",
                "repair165:regret_vs_frozen",
                "N165-R02",
                f"repaired16_165 eb minus frozen eb on Origin159 frozen references (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, hidden-32",
                neg(ev_sum["repair_macro_eb"][f"N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )
    events.append(
        ev(
            "learning",
            "pass_barrier_d4_gauge_diag",
            "repair165:cn2_d4_pass_barrier",
            "N165-R02",
            "D4-komi + STN pass-barrier held-out test metrics on go9_cn and go13_cn (P3)",
            "max_fanout=0.1562 (<0.20), max_midgame_pass=0.0055 (<0.05), max_parity_err=0.0487 (<=0.15)",
            "equal_logical_iterations_N32",
            "2 Chinese-Go lanes x 256 test roots",
            None,
            comp(
                [
                    RUN / "learning165/EVAL165_SUMMARY.json",
                    C.D / "C03_CHECK.json",
                    C.D / "C06_CHECK.json",
                ],
                "CN2 D4 repair and P3 summary",
            ),
            True,
            "diagnostic",
            "repair_eval",
        )
    )

    # R03 / C04 & C07: 100% teacher-free Ab-Initio small-NN Gen 0->3 held-out regret & I9 diagnostic
    ab_ev = C.read(RUN / "learning165/ABINITIO_EVAL165.json")
    ab_comp = comp(
        glob.glob(str(RUN / "learning165/abinitio_eval165/*.npz")),
        "ab-initio Gen 0..3 held-out evaluation arrays",
    )
    for w in (8, 16):
        events.append(
            ev(
                "decision",
                "typed_regret_abinitio_gen3_vs_gen0",
                "abinitio:regret_gen3_vs_gen0",
                "N165-R03",
                f"100% teacher-free AbInitio_w{w} Gen 3 minus Gen 0 on ABINITIO8_165 test roots (N=32)",
                "minus typed regret difference (six-family macro, test roots)",
                f"abinitio_N32_w{w}",
                "8 lanes (6 families) x 256 test roots, zero teacher",
                neg(ab_ev["macro_diffs"][f"w{w}_N32_g3_minus_g0"]),
                ab_comp,
                False,
                "finite_empirical_panel",
                "abinitio_eval",
            )
        )
    events.append(
        ev(
            "learning",
            "abinitio_selfplay_convergence_diag",
            "abinitio:selfplay_and_i9_diag",
            "N165-R03",
            "I9=0 cryptographic zero-teacher provenance, 64 checkpoints, and N=32 fan-out collapse (P7)",
            "I9=0 hits, w8 fanout cut 2.86x, w16 fanout cut 2.56x, w16 closes 91% of N=32 gap to w32",
            "abinitio_zero_teacher_audit",
            "8 lanes x 2 widths x 4 gens (64 checkpoints)",
            None,
            comp(
                [
                    RUN / "learning165/ABINITIO_EVAL165.json",
                    C.D / "C04_CHECK.json",
                    C.D / "C07_CHECK.json",
                ],
                "ab-initio I9 and P7 checks",
            ),
            True,
            "diagnostic",
            "abinitio_eval",
        )
    )

    # R04 / C05: Amdahl-Roofline width iteration velocity (diagnostic)
    events.append(
        ev(
            "cost",
            "abinitio_roofline_velocity_diag",
            "cost:abinitio_roofline_velocity",
            "N165-R04",
            "Equal-CPU MCTS iteration velocity of compact w8/w16 vs w32 under QUARTZ165_V5_EB=1 (P8)",
            "action_bound=(1.491x w8, 1.200x w16), macro=(1.152x w8, 1.066x w16), omok=1.994x w8",
            "equal_cpu_velocity_diagnostic",
            "ABINITIO8_165 (8 lanes, 6 families)",
            None,
            comp(
                [RUN / "timing165/ABINITIO_SPEED165.json", C.D / "C05_CHECK.json"],
                "ab-initio roofline speed",
            ),
            True,
            "diagnostic",
            "abinitio_speed",
        )
    )

    # R05 / C05 & C06: reuse165 complete CPU, V5_eb diagnostic, G5d server audit, G4 budget tail, universal EB rule
    tm = C.read(RUN / "timing165/TIMING165.json")["ratios"]
    tcomp = comp(glob.glob(str(RUN / "timing165/*.npz")), "paired 6-arm timing arrays")
    for n in (32, 128):
        r = tm[f"reuse_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_reuse_vs_V2",
                "reuse165:complete_cost",
                "N165-R05",
                f"mcts_demo165 V2 vs V2 + capped 32 MiB/thread cross-TypeId TtPool164 (N={n})",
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
        v5eb = tm[f"v5eb_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_v5eb_vs_V2",
                "v5eb:complete_cost",
                "N165-R05",
                f"mcts_demo164 V2 vs mcts_demo165 V5_eb (N={n}, diagnostic bundle timing)",
                f"1 - 1/ratio at N = {n} (diagnostic)",
                f"same_decisions_fixed_N{n}",
                "23 lanes x 64 test roots x 3 repeats, frozen hidden-32",
                dict(
                    gain=1.0 - 1.0 / v5eb["ratio"],
                    lower=1.0 - 1.0 / v5eb["ci95"][0],
                    upper=1.0 - 1.0 / v5eb["ci95"][1],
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
            "reuse165:server_g5d",
            "N165-R05",
            "4,600-query interleaved 23-lane (6-TypeId) V5_eb server audit + rollback0 control (G5d)",
            "max_pool=31.968 MiB <= 32 MiB, RSS drift=+1.57 MiB <= 16 MiB, 906,044 hits, rb0=0 B",
            "server_lifecycle_4600_queries",
            "200 rounds x 23 lanes (6 move TypeIds)",
            None,
            comp(
                [RUN / "timing165/TT_SERVER_AUDIT165.json", C.D / "C05_CHECK.json"],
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
            for f in glob.glob(str(RUN / "regime165/*.json"))
            if not f.endswith("REGIME165.json")
        ],
        "G4 regime records",
    )
    events.append(
        ev(
            "regime",
            "overshoot_share_reduction_over_1_5",
            "reuse165:budget_tail",
            "N165-R05",
            "V2 (mcts_demo164) minus V5_eb (mcts_demo165) budgeted queries > 1.5x",
            "paired share above 1.5x budget, V2 minus V5_eb (8,832 queries; V5_eb=0/8832)",
            "origin160_C08_budgets",
            "23 lanes x 2 models x 64 test roots x 3 targets",
            tail_panel(),
            rcomp,
            False,
            "finite_empirical_panel",
            "regime_panel",
        )
    )
    for n in (32, 128):
        events.append(
            ev(
                "decision",
                "typed_regret_difference_eb_minus_last",
                "rule:eb_repaired165",
                "N165-R05",
                f"repaired16_165 universal eb minus override-corrected engine move (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, repaired16_165",
                neg(ev_sum["rules_repaired16_23"][f"eb_vs_last_N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )

    # R06 / C06 & C09: strictly segregated 8-engine external diagnostic
    events.append(
        ev(
            "learning",
            "hetero_external_8engine_diag",
            "external:hetero_8engine_segregated165",
            "N165-R06",
            "segregated 8-engine / 6-family external probe and terminal matches incl. AbInitio_w16_G3 (diagnostic_only=True)",
            "probe rep +0.0229 (ab16 OpenSpiel 98.4%, Pons 67.2%); games V2=0.179->V5eb=0.242->Ab16=0.344",
            "segregated_external_engines",
            "8 engines across all 6 families (never mixed into G1-G7)",
            None,
            comp(
                [
                    RUN / "external165/HETERO_PROBE165.json",
                    RUN / "external165/HETERO_GAMES165.json",
                ],
                "segregated external diagnostics",
            ),
            True,
            "diagnostic",
            "external_segregated",
        )
    )

    # R07 / C02, C04, C05, C06, C07, C08: exact identity I1-I9 & Holm B=20,000 stability (diagnostic)
    events.append(
        ev(
            "decision",
            "identity_mismatches",
            "identity:panels_i1_i9_and_c08",
            "N165-R07",
            "C02 I1-I6+cap4, C03 I7, C04 I9, C05 timing, C06 I8+frozen, C07 E4 (1,165,824), C08 bit-id + 864 tests",
            "exact zero mismatches across I1-I9 and bit-identical git archive HEAD rebuild",
            "fixed_logical_diagnostic",
            "all 23 lanes",
            None,
            comp(
                [
                    C.D / "C02_CHECK.json",
                    C.D / "C04_CHECK.json",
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
            "selection:holm_20k_stability165",
            "N165-R07",
            "32-seed Holm step-down stability at B=20,000 (origin165 seed namespace, delta=0.010)",
            "hybrid flip rate 0.00000 (23/23 exact); last 0.00679 (22/23 exact)",
            "holm_calibration_to_test_20k",
            "23 lanes x 32 replicate seeds",
            None,
            comp(
                [RUN / "learning165/SELECTION165.json", C.D / "C07_CHECK.json"],
                "selection stability",
            ),
            True,
            "diagnostic",
            "selection",
        )
    )

    # R08 / C08-C09: gate levels (diagnostic) and low-load equal-CPU game panels (empirical)
    deploy = RUN / "deploy165/DEPLOY165.json"
    events.append(
        ev(
            "deploy",
            "gate_level",
            "gate:deploy_level165",
            "N165-R08",
            "R08 G1-G7 + G5d monotonic gate (C08 -> C09)",
            "reuse165=D3; V5eb_rep16_165=D1(G6:go13_cn,go13_jp); V2eb_rep16_165=D1(G6:macro=0.489, 0/23 fails)",
            "gate165_thresholds",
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
    games = C.read(RUN / "games165/GAMES165.json")["panels"]
    gcomp = comp(
        [RUN / "games165" / f"{l}.json.gz" for l in E.lanes()], "low-load game records"
    )
    for pkey, consumer, cid, resource in (
        (
            "V5eb_rep16_165_vs_V2_frozen32_23",
            "games:V5eb_rep16_165_vs_V2_frozen32_23",
            "N165-R08",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V5eb_rep16_165_vs_V2_frozen32_cn2",
            "games:V5eb_rep16_165_vs_V2_frozen32_cn2",
            "N165-R02",
            "low_load_equal_cpu_games_cn2",
        ),
        (
            "V2eb_rep16_165_vs_V2_rep16_165_23",
            "games:V2eb_rep16_165_vs_V2_rep16_165_23",
            "N165-R05",
            "low_load_equal_cpu_games_23",
        ),
        (
            "AbInitio_w8_G3_vs_Gen0_w8",
            "games:AbInitio_w8_G3_vs_Gen0_w8",
            "N165-R03",
            "low_load_equal_cpu_games_abinitio8_w8_g0",
        ),
        (
            "AbInitio_w16_G3_vs_Gen0_w16",
            "games:AbInitio_w16_G3_vs_Gen0_w16",
            "N165-R03",
            "low_load_equal_cpu_games_abinitio8_w16_g0",
        ),
        (
            "AbInitio_w8_G3_V5eb_vs_V2_frozen32",
            "games:AbInitio_w8_G3_V5eb_vs_V2_frozen32",
            "N165-R04",
            "low_load_equal_cpu_games_abinitio8_w8_fz",
        ),
        (
            "AbInitio_w16_G3_V5eb_vs_V2_frozen32",
            "games:AbInitio_w16_G3_V5eb_vs_V2_frozen32",
            "N165-R04",
            "low_load_equal_cpu_games_abinitio8_w16_fz",
        ),
        (
            "SmallNN_evb_vs_frozen_w8",
            "games:SmallNN_evb_vs_frozen_w8_go9cn",
            "N165-R02",
            "low_load_equal_cpu_games_cls_go9cn_w8",
        ),
        (
            "SmallNN_evb_vs_frozen_w16",
            "games:SmallNN_evb_vs_frozen_w16_go9cn",
            "N165-R02",
            "low_load_equal_cpu_games_cls_go9cn_w16",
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
        "EVENTS165",
        len(out),
        json.dumps(
            [
                dict(u=e["unit"], c=e["candidate_id"], d=e["diagnostic"], p=e["panel"])
                for e in out
            ]
        )[:2500],
    )
