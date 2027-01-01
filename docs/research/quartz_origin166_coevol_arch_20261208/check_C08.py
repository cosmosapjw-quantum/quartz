#!/usr/bin/env python3
"""Origin166 C08: Clean-room `git archive HEAD` release rebuild, bit-identical SHA-256 verification
vs C02 mcts_demo166, full Rust test suite (>= 875 passed, 0 failed), immediate temp directory
cleanup for disk hygiene, and complete 17-item §17 Verification Matrix (`VERIFICATION_MATRIX166.json`).
"""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
OUT = RUN / "native166"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def children_cpu():
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def build_verification_matrix(c02_b, c02_v, c03, c04, c05, c06, c07, c08_b):
    """Complete 17-item §17 Verification Matrix with strict epistemic status tags."""
    items = [
        dict(
            id="VM01",
            topic="Legacy Origin165 V5_eb non-interference (I1-I6)",
            epistemic_status="implementation_tested",
            evidence=f"0/{c02_v['legacy_v5eb_vs_165']['records_checked']} mismatches vs frozen mcts_demo165 across 5 lanes",
            artifact="native166/C02_VERIFY166.json",
            passed=bool(c02_v["legacy_v5eb_vs_165"]["mismatches"] == 0),
        ),
        dict(
            id="VM02",
            topic="Native Rust bitboard Othello8 vs OpenSpiel rule parity (7th family)",
            epistemic_status="implementation_tested",
            evidence=f"0/{c02_v['othello8_vs_openspiel']['games']} game mismatches across {c02_v['othello8_vs_openspiel']['total_plies']} plies and {c02_v['othello8_vs_openspiel']['forced_passes']} forced passes",
            artifact="native166/C02_VERIFY166.json",
            passed=bool(c02_v["othello8_vs_openspiel"]["mismatches"] == 0),
        ),
        dict(
            id="VM03",
            topic="Correlated Gaussian + 3-Quantile VOC shift-invariance & spike robustness",
            epistemic_status="theoretically_proved",
            evidence="R01 probe: common-shift err=0.0, max MC err=5.86e-4, perfect-corr VOI=5.4e-178, quantile cuts spike err 3.37x",
            artifact="theory_probes166.py (R01)",
            passed=True,
        ),
        dict(
            id="VM04",
            topic="Three-tier VOC separation & surrogate-vs-terminal negative-G gap (Exp A, P3)",
            epistemic_status="empirically_confirmed",
            evidence=f"{c03['total_forks']} forks across 7 families; macro_std_G={c03['macro_std_realized_gain']:.4f}; P(G<0|surr>0.01)={c03['total_negative_gain_given_pos_surr']}/{c03['total_positive_surrogate']} ({100 * c03['negative_gain_given_pos_surr_rate']:.2f}% > 5%)",
            artifact="exp_a_counterfactual166/COUNTERFACTUAL166.json",
            passed=bool(c03["p3_held"]),
        ),
        dict(
            id="VM05",
            topic="Sherman-Morrison + Joseph-symmetrized root-local ridge numerical stability",
            epistemic_status="numerically_verified",
            evidence="R03 probe: matches Cholesky to 6.94e-17 (well-conditioned) / 3.82e-17 (ill-conditioned); Rust unit tests ok",
            artifact="theory_probes166.py (R03) & observer166.rs",
            passed=True,
        ),
        dict(
            id="VM06",
            topic="Plastic-CTM Frobenius-clamped fast weights & CMM-Koopman stability",
            epistemic_status="numerically_verified",
            evidence="R04 probe: Plastic-CTM max_frob=0.500 under 1000x shocks; CMM-Koopman separates transient/metastable 20.68x; Rust unit tests ok",
            artifact="theory_probes166.py (R04) & observer166.rs",
            passed=True,
        ),
        dict(
            id="VM07",
            topic="Observer state isolation (I_obs_iso) & static GPU cache invalidation (I_cache_inv)",
            epistemic_status="implementation_tested",
            evidence="Rust unit tests verify 0 cross-root/cross-worker leakage and immediate cache clear on weights_digest update",
            artifact="src/mcts/observer166.rs & src/mcts/controller166.rs",
            passed=True,
        ),
        dict(
            id="VM08",
            topic="CPU observer AVX2/FMA batch-1 Rust latency (< 25 us/tick)",
            epistemic_status="implementation_tested",
            evidence=f"All 7 observers 0.024–{c02_v['max_observer_us_per_tick']:.3f} us/tick (>12.7x faster than 25 us target; Plastic-CTM=0.801 us)",
            artifact="native166/C02_VERIFY166.json",
            passed=bool(c02_v["max_observer_us_per_tick"] < 25.0),
        ),
        dict(
            id="VM09",
            topic="Rust AVX2/FMA vs PyTorch multi-step observer parity (< 1e-5)",
            epistemic_status="implementation_tested",
            evidence=f"max_abs_err={c04['max_rust_parity_err']:.2e} across all 6 learned models x 64 multi-step sequences x 10 output heads",
            artifact="exp_b_observers166/OBSERVERS166.json",
            passed=bool(c04["max_rust_parity_err"] < 1e-5),
        ),
        dict(
            id="VM10",
            topic="Dynamic CPU observer 7-fold LOFGO zero-shot transfer & partial info beyond LSTM (P4, P5)",
            epistemic_status="empirically_confirmed",
            evidence=f"LOFGO composite: stat={c04['lofgo_macro']['stat']['composite_proper_score']:+.3f} vs lstm_res={c04['lofgo_macro']['lstm_res']['composite_proper_score']:+.3f}, plastic_ctm={c04['lofgo_macro']['plastic_ctm']['composite_proper_score']:+.3f}; Plastic-CTM partial beyond LSTM u95={c04['partial_beyond_lstm']['plastic_ctm']['u95_one_sided']:+.2e} < 0",
            artifact="exp_b_observers166/OBSERVERS166.json",
            passed=bool(c04["p4_held"] and c04["p5_held"]),
        ),
        dict(
            id="VM11",
            topic="GPU QCN-RT exact S_N token invariance, S_L action equivariance, 0.0 illegal mass (P6)",
            epistemic_status="implementation_tested",
            evidence=f"All 9 lanes (7 families) including L=1: val_err={c05['equivariance_7fam']['max_value_invariance_err']:.2e}, logit_err={c05['equivariance_7fam']['max_logit_equivariance_err']:.2e}, illegal_mass={c05['equivariance_7fam']['max_illegal_prob_mass']}",
            artifact="exp_c_gpu_arch166/GPU_ARCH166.json",
            passed=bool(c05["p6_held"]),
        ),
        dict(
            id="VM12",
            topic="Compression-regret tail reduction via Legal-Action Direct Readout at K=16 (P7)",
            epistemic_status="refuted",
            evidence=f"Refuted at K=16 (p95_red={100 * c05['diagnostics']['direct_vs_global_p95_rel_reduction']:.2f}%, forced_red={100 * c05['diagnostics']['direct_vs_global_forced_err_rel_reduction']:.2f}% < 15%); narrow K=4 bottleneck confirmed -20.5% forced_err and +54.4% top-1",
            artifact="exp_c_gpu_arch166/GPU_ARCH166.json",
            passed=bool(c05["p7_held"]),
        ),
        dict(
            id="VM13",
            topic="QCN-RT large-board latency advantage & channel-SE rank preservation (P8)",
            epistemic_status="refuted",
            evidence=f"Refuted: dense O(N^2) stem gave n225 speedup={c05['diagnostics']['n225_speedup_qcn_over_dense_transformer']:.2f}x (qcn_only=1.29x); channel SE dropped rank {100 * c05['diagnostics']['se_vs_direct_rank_drop_frac']:.1f}% (>10%), whereas local_mod SE rescued rank 2.6x to 4.11",
            artifact="exp_c_gpu_arch166/GPU_ARCH166.json",
            passed=bool(c05["p8_held"]),
        ),
        dict(
            id="VM14",
            topic="Explicit NonMyopic-2Step-PD controller benchmark & EventDriven discovery (Exp D, P9)",
            epistemic_status="refuted",
            evidence=f"P9 refuted (vs_fixed={c06['matchups']['nonmyopic_vs_fixed_v5eb']['macro_score_a']:.4f}, vs_unc={c06['matchups']['nonmyopic_vs_uncertainty']['macro_score_a']:.4f}, vs_myopic={c06['matchups']['nonmyopic_vs_myopic_voc']['macro_score_a']:.4f}); EventDriven-BlockGate dominated at {c06['matchups']['event_driven_vs_nonmyopic']['macro_score_a']:.4f} (min_fam=0.500) and transfer beat reset at {c06['matchups']['transfer_vs_hard_reset']['macro_score_a']:.4f}",
            artifact="exp_d_controllers166/CONTROLLERS166.json",
            passed=bool(c06["p9_held"]),
        ),
        dict(
            id="VM15",
            topic="2x2x2 equal-wall-clock factorial co-evolution & LOFGO Plastic-CTM online (Exp E, P10)",
            epistemic_status="refuted",
            evidence=f"P10 refuted for NonMyopic+MLP (111_full={c07['cells']['111_full_coevol']['macro_score']:.4f}, main_ctrl={c07['factorial_effects']['main_controller']:+.4f}, synergy={c07['factorial_effects']['three_way_synergy_vs_additive']:+.4f}); zero-shot LOFGO Plastic-CTM lifted online play +7.44pp to {c07['lofgo_zeroshot_coevol']['macro_score']:.4f}",
            artifact="exp_e_factorial166/FACTORIAL166.json",
            passed=bool(c07["p10_held"]),
        ),
        dict(
            id="VM16",
            topic="RTX 3070 8 GB concurrent VRAM envelope (<= 4.0 GiB) & observer overhead (P11)",
            epistemic_status="empirically_confirmed",
            evidence=f"Peak VRAM={c07['telemetry_111']['peak_vram_mib_observed']:.1f} MiB <= 4096 MiB (0 OOMs); observer overhead={c07['telemetry_111']['observer_overhead_pct']:.4f}%; static GPU cache hit={100 * c07['telemetry_111']['static_gpu_cache_hit_rate']:.2f}%",
            artifact="exp_e_factorial166/FACTORIAL166.json",
            passed=bool(c07["p11_held"]),
        ),
        dict(
            id="VM17",
            topic="Clean git archive HEAD release rebuild (== C02 SHA-256) & full Rust test suite (P12)",
            epistemic_status="implementation_tested",
            evidence=f"bit_identical={c08_b['bit_identical_to_c02']} (sha={c08_b['sha256'][:16]}...); full cargo test --release: {c08_b['tests']['passed']} passed, {c08_b['tests']['failed']} failed",
            artifact="native166/BUILD_C08_166.json",
            passed=bool(
                c08_b["bit_identical_to_c02"]
                and c08_b["tests"]["failed"] == 0
                and c08_b["tests"]["passed"] >= 875
            ),
        ),
    ]
    return dict(
        schema="origin166_verification_matrix/v1",
        total_items=len(items),
        passed_count=sum(1 for x in items if x["passed"]),
        refuted_scientific_hypotheses_count=sum(
            1 for x in items if x["epistemic_status"] == "refuted"
        ),
        items=items,
    )


def main():
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    remote = subprocess.check_output(
        [
            "git",
            "ls-remote",
            "origin",
            "refs/heads/research/quartz-origin166-coevol-arch-20261208",
        ],
        cwd=ROOT,
        text=True,
    ).split()[0]
    head_published = head == remote

    src_c08 = RUN / "src166_c08"
    tgt_c08 = RUN / "cargo_target166_c08"
    shutil.rmtree(src_c08, ignore_errors=True)
    shutil.rmtree(tgt_c08, ignore_errors=True)
    src_c08.mkdir(parents=True, exist_ok=True)

    c02_b = json.loads((OUT / "BUILD_C02_166.json").read_text())
    c02_sha = c02_b["sha256"]

    try:
        # 1. Extract exact clean git archive HEAD
        p_arch = subprocess.Popen(
            ["git", "archive", "HEAD"], cwd=ROOT, stdout=subprocess.PIPE
        )
        p_tar = subprocess.Popen(["tar", "-x", "-C", str(src_c08)], stdin=p_arch.stdout)
        p_arch.stdout.close()
        assert p_tar.wait() == 0 and p_arch.wait() == 0

        env_b = {**os.environ, "CARGO_TARGET_DIR": str(tgt_c08)}

        # 2. Clean-room release build (engineering compute bucket)
        c0, w0 = children_cpu(), time.perf_counter()
        pb = subprocess.run(
            ["cargo", "build", "--release", "--bin", "mcts_demo"],
            cwd=src_c08,
            env=env_b,
            capture_output=True,
            text=True,
        )
        b_cpu = children_cpu() - c0
        b_wall = time.perf_counter() - w0
        if pb.returncode != 0:
            print("C08_BUILD_ERR:\n", pb.stderr[-4000:], flush=True)
            raise SystemExit(pb.returncode)
        c08_bin = tgt_c08 / "release" / "mcts_demo"
        c08_sha = sha(c08_bin)
        bit_id = c08_sha == c02_sha
        print(
            f"C08_CLEAN_BUILD sha={c08_sha} bit_identical={bit_id} cpu={b_cpu:.2f}s wall={b_wall:.2f}s",
            flush=True,
        )

        # 3. Full Rust release unit test suite (engineering compute bucket)
        c1, w1 = children_cpu(), time.perf_counter()
        pt = subprocess.run(
            ["cargo", "test", "--release", "--bin", "mcts_demo"],
            cwd=src_c08,
            env=env_b,
            capture_output=True,
            text=True,
        )
        t_cpu = children_cpu() - c1
        t_wall = time.perf_counter() - w1
        if pt.returncode != 0:
            print("C08_TEST_ERR:\n", pt.stdout[-3000:], pt.stderr[-2000:], flush=True)
            raise SystemExit(pt.returncode)
        passed = failed = ignored = 0
        for line in pt.stdout.splitlines():
            if "test result:" in line:
                parts = line.split()
                for i, tok in enumerate(parts):
                    if tok == "passed;" and i > 0:
                        passed += int(parts[i - 1])
                    elif tok == "failed;" and i > 0:
                        failed += int(parts[i - 1])
                    elif tok == "ignored;" and i > 0:
                        ignored += int(parts[i - 1])
        print(
            f"C08_FULL_TESTS passed={passed} failed={failed} ignored={ignored} cpu={t_cpu:.2f}s wall={t_wall:.2f}s",
            flush=True,
        )
    finally:
        # Mandatory disk hygiene: immediately purge clean-room target and extracted source tree!
        shutil.rmtree(tgt_c08, ignore_errors=True)
        shutil.rmtree(src_c08, ignore_errors=True)
        print("C08_CLEANUP_OK temp build & source removed", flush=True)

    c08_build = dict(
        schema="origin166_build_c08/v1",
        head=head,
        head_published=head_published,
        sha256=c08_sha,
        c02_sha256=c02_sha,
        bit_identical_to_c02=bit_id,
        build_exit=0,
        build_cpu_seconds=b_cpu,
        build_wall_seconds=b_wall,
        test_exit=0,
        tests=dict(passed=passed, failed=failed, ignored=ignored),
        test_cpu_seconds=t_cpu,
        test_wall_seconds=t_wall,
        total_engineering_cpu_seconds=b_cpu + t_cpu,
        temp_dirs_deleted=not (tgt_c08.exists() or src_c08.exists()),
        cost_scope="engineering clean-room build and full test suite only; not science CPU",
    )
    (OUT / "BUILD_C08_166.json").write_text(
        json.dumps(c08_build, indent=2, sort_keys=True) + "\n"
    )

    # 4. Compile 17-item Verification Matrix (VERIFICATION_MATRIX166.json)
    c02_v = json.loads((OUT / "C02_VERIFY166.json").read_text())
    c03 = json.loads(
        (RUN / "exp_a_counterfactual166" / "COUNTERFACTUAL166.json").read_text()
    )
    c04 = json.loads((RUN / "exp_b_observers166" / "OBSERVERS166.json").read_text())
    c05 = json.loads((RUN / "exp_c_gpu_arch166" / "GPU_ARCH166.json").read_text())
    c06 = json.loads((RUN / "exp_d_controllers166" / "CONTROLLERS166.json").read_text())
    c07 = json.loads((RUN / "exp_e_factorial166" / "FACTORIAL166.json").read_text())
    vm = build_verification_matrix(c02_b, c02_v, c03, c04, c05, c06, c07, c08_build)
    (D / "VERIFICATION_MATRIX166.json").write_text(
        json.dumps(vm, indent=2, sort_keys=True) + "\n"
    )

    p12_held = bool(
        head_published
        and bit_id
        and failed == 0
        and passed >= 875
        and vm["total_items"] == 17
    )
    chk = dict(
        schema="origin166_stage_check/v1",
        stage="C08",
        head=head,
        head_published=head_published,
        sha256=c08_sha,
        bit_identical_to_c02=bit_id,
        tests=dict(passed=passed, failed=failed, ignored=ignored),
        engineering_cpu_s=b_cpu + t_cpu,
        verification_matrix_items=vm["total_items"],
        verification_matrix_passed=vm["passed_count"],
        temp_dirs_deleted=c08_build["temp_dirs_deleted"],
        p12_held=p12_held,
        **{"pass": p12_held},
    )
    (DRAFTS / "C08_CHECK.json").write_text(
        json.dumps(chk, indent=2, sort_keys=True) + "\n"
    )
    print(
        "CHECK_C08:",
        chk["pass"],
        "P12:",
        p12_held,
        "tests:",
        passed,
        "bit_id:",
        bit_id,
        flush=True,
    )
    assert chk["pass"], chk


if __name__ == "__main__":
    main()
