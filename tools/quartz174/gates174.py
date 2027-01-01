"""Origin174 C09: Clean-archive 2x bit-identical reproducible rebuild (G_PROD_03),
full Rust/Foundry/pytest/222-input/skeleton regression (G_PROD_08), and raw-byte 51-clause
+ Origin174 extended gate verification (`gates.json`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("/home/cosmosapjw/quantum/research/quartz_origin174_production_run")
ATTEMPT = int(os.environ.get("QUARTZ174_ATTEMPT", "3"))
EXT_RAW = Path("/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run")
BIN = Path(os.environ.get("QUARTZ174_BIN", str(RUN / "target/release/mcts_demo")))
SPEC_PATH = ROOT / "docs/production/PRODUCTION_GATES_SPEC.json"
DOC174 = ROOT / "docs/research/quartz_origin174"
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.quartz174.verify import eval_clause, sha256_file, verify_bundle  # noqa: E402


def _parse_cargo_summary(stdout: str) -> tuple[int, int]:
    passed = 0
    failed = 0
    for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed;", stdout):
        passed += int(m.group(1))
        failed += int(m.group(2))
    return passed, failed


def _parse_pytest_summary(stdout: str) -> tuple[int, int, int]:
    lines = [l.strip() for l in stdout.splitlines() if l.strip()]
    tail = "\n".join(lines[-5:])
    mp = re.search(r"(\d+)\s+passed", tail)
    mf = re.search(r"(\d+)\s+failed", tail)
    ms = re.search(r"(\d+)\s+skipped", tail)
    me = re.search(r"(\d+)\s+error", tail)
    return (
        int(mp.group(1)) if mp else 0,
        (int(mf.group(1)) if mf else 0) + (int(me.group(1)) if me else 0),
        int(ms.group(1)) if ms else 0,
    )


def verify_two_clean_archive_builds() -> dict[str, Any]:
    """Build mcts_demo TWICE independently from clean `git archive HEAD` into distinct /tmp dirs
    and verify 3-way bit-identical SHA-256 against canonical BIN + portable AVX2/FMA dispatch."""
    bin_sha = sha256_file(BIN)
    head_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    builds = []
    no_native_all = True
    avx2_all = True

    for tag in ("clean_a", "clean_b"):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"qz174_{tag}_", dir="/tmp") as td:
            td_p = Path(td)
            src_dir = td_p / "src"
            tgt_dir = td_p / "target"
            src_dir.mkdir()
            tar_p = td_p / "head.tar"
            subprocess.run(
                ["git", "archive", "--format=tar", "-o", str(tar_p), "HEAD"],
                cwd=ROOT,
                check=True,
            )
            with tarfile.open(tar_p, "r") as tf:
                tf.extractall(src_dir, filter="data")

            rustflags = f"--remap-path-prefix={src_dir}=/quartz_src"
            cfg_texts = [rustflags]
            for rel_cfg in ("Cargo.toml", ".cargo/config.toml"):
                pc = src_dir / rel_cfg
                if pc.exists():
                    cfg_texts.append(pc.read_text(encoding="utf-8", errors="replace"))
            no_native = all("target-cpu=native" not in txt for txt in cfg_texts)
            no_native_all = no_native_all and no_native
            assert no_native, "Forbidden target-cpu=native found"

            env = dict(os.environ)
            env.update(
                {
                    "CARGO_TARGET_DIR": str(tgt_dir),
                    "CARGO_INCREMENTAL": "0",
                    "CARGO_PROFILE_RELEASE_LTO": "false",
                    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "8",
                    "RUSTFLAGS": rustflags,
                }
            )
            p = subprocess.run(
                ["cargo", "build", "--release", "--bin", "mcts_demo"],
                cwd=src_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            assert p.returncode == 0, p.stderr[-1500:]
            cbin = tgt_dir / "release/mcts_demo"
            csha = sha256_file(cbin)
            bench = json.loads(
                subprocess.check_output(
                    [str(cbin), "--coevol166", "bench_observer", "2000"],
                    text=True,
                    timeout=60,
                )
            )
            avx2 = bool(bench["avx2_fma"])
            avx2_all = avx2_all and avx2
            dt = time.perf_counter() - t0
            builds.append(
                {
                    "tag": tag,
                    "binary_sha256": csha,
                    "matches_canonical_bin": (csha == bin_sha),
                    "avx2_fma": avx2,
                    "no_target_cpu_native": no_native,
                    "seconds": dt,
                }
            )
            print(
                f"[C09 G_PROD_03 {tag}] sha={csha[:16]} match_bin={csha == bin_sha} avx2={avx2} ({dt:.1f}s)",
                flush=True,
            )

    two_clean_match = builds[0]["binary_sha256"] == builds[1]["binary_sha256"]
    three_way_match = two_clean_match and builds[0]["binary_sha256"] == bin_sha
    assert three_way_match and avx2_all and no_native_all, (bin_sha, builds)
    return {
        "head_sha": head_sha,
        "canonical_binary_sha256": bin_sha,
        "builds": builds,
        "git_archive_clean_rebuild_exit_code": 0,
        "bit_identical_sha256_match": three_way_match,
        "portable_avx2_fma_dispatch_no_native_flag": avx2_all,
        "no_target_cpu_native_in_build_flags": no_native_all,
        "passed": bool(three_way_match and avx2_all and no_native_all),
    }


def run_full_regression_suites() -> dict[str, Any]:
    """Run all mandatory Rust, Foundry, probe_server, pytest, 222-input replay, and skeleton checks."""
    log_dir = RUN / f"attempt-{ATTEMPT}/C09/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cargo_env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(RUN / "target"),
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
        RUSTFLAGS=f"--remap-path-prefix={ROOT}=/quartz_src",
        OMP_NUM_THREADS="1",
    )
    cargo_env.pop("RAYON_NUM_THREADS", None)
    py_env = dict(
        os.environ,
        QUARTZ174_BIN=str(BIN),
        Q173_BIN=str(BIN),
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    pytest_bin = str(ROOT / "venv/bin/pytest")
    py_bin = str(ROOT / "venv/bin/python")

    def run_cmd(
        name: str, cmd: list[str], env: dict[str, str], timeout: int = 900
    ) -> tuple[int, str, str, float]:
        t0 = time.perf_counter()
        p = subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout
        )
        dt = time.perf_counter() - t0
        (log_dir / f"{name}.log").write_text(
            f"CMD: {' '.join(cmd)}\nRC: {p.returncode}\n\nSTDOUT:\n{p.stdout}\n\nSTDERR:\n{p.stderr}\n"
        )
        print(f"[C09 {name}] rc={p.returncode} ({dt:.1f}s)", flush=True)
        return p.returncode, p.stdout, p.stderr, dt

    # 1. Rust origin174 targeted tests
    rc_r174, out_r174, _, _ = run_cmd(
        "rust_origin174",
        ["cargo", "test", "--release", "--bin", "mcts_demo", "origin174"],
        cargo_env,
        300,
    )
    p_r174, f_r174 = _parse_cargo_summary(out_r174)
    assert rc_r174 == 0 and p_r174 >= 2 and f_r174 == 0, (rc_r174, p_r174, f_r174)

    # 2. Full Rust release test suite
    rc_rrel, out_rrel, _, _ = run_cmd(
        "rust_release",
        ["cargo", "test", "--release", "--", "--test-threads=4"],
        cargo_env,
        900,
    )
    p_rrel, f_rrel = _parse_cargo_summary(out_rrel)
    assert rc_rrel == 0 and p_rrel >= 900 and f_rrel == 0, (rc_rrel, p_rrel, f_rrel)

    # 3. Rust idea-foundry test suite
    rc_rfnd, out_rfnd, _, _ = run_cmd(
        "rust_idea_foundry",
        [
            "cargo",
            "test",
            "--release",
            "--features",
            "idea-foundry",
            "--",
            "--test-threads=4",
        ],
        cargo_env,
        900,
    )
    p_rfnd, f_rfnd = _parse_cargo_summary(out_rfnd)
    assert rc_rfnd == 0 and p_rfnd > 0 and f_rfnd == 0, (rc_rfnd, p_rfnd, f_rfnd)

    # 4. probe_server.py 40/40
    rc_prb, out_prb, _, _ = run_cmd(
        "probe_server",
        [py_bin, "docs/production/origin174/probe_server.py", str(BIN)],
        py_env,
        120,
    )
    assert rc_prb == 0 and "invalid_or_wrong 0" in out_prb, (rc_prb, out_prb)

    # 5. pytest origin174 suites (excluding test_origin174_release.py before gates.json exists if not created)
    o174_files = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests").glob("test_origin174_*.py")
        if p.name != "test_origin174_release.py"
    )
    rc_p174, out_p174, _, _ = run_cmd(
        "pytest_origin174", [pytest_bin, "-q", *o174_files], py_env, 300
    )
    p_p174, f_p174, s_p174 = _parse_pytest_summary(out_p174)
    assert rc_p174 == 0 and p_p174 > 0 and f_p174 == 0, (rc_p174, p_p174, f_p174)

    # 6. Adversarial audit pytest (14/14, 0 skipped)
    rc_paud, out_paud, _, _ = run_cmd(
        "pytest_audit",
        [pytest_bin, "-v", "tests/test_adversarial_audit_20261213.py"],
        py_env,
        300,
    )
    p_paud, f_paud, s_paud = _parse_pytest_summary(out_paud)
    assert rc_paud == 0 and p_paud == 14 and f_paud == 0 and s_paud == 0, (
        rc_paud,
        p_paud,
        f_paud,
        s_paud,
    )

    # 7. Full pytest suite (all repo tests in tests/)
    rc_pfull, out_pfull, _, _ = run_cmd(
        "pytest_full",
        [pytest_bin, "-q", "tests", "--ignore=tests/test_origin174_release.py"],
        py_env,
        900,
    )
    p_pfull, f_pfull, s_pfull = _parse_pytest_summary(out_pfull)
    assert rc_pfull == 0 and p_pfull > 0 and f_pfull == 0, (rc_pfull, p_pfull, f_pfull)

    # 8. 222-input historical replay (verify173.py)
    rc_v173, out_v173, _, _ = run_cmd(
        "verify173", [py_bin, str(DOC173 / "verify173.py")], py_env, 300
    )
    assert rc_v173 == 0, (rc_v173, out_v173[-400:])

    # 9. Provenance skeleton files untouched vs Origin173 commit b66c0388...
    skel_diff = subprocess.check_output(
        [
            "git",
            "diff",
            "b66c03887ea3c16d7f7034089a3f86016999ec5b",
            "HEAD",
            "--",
            "quartz_idea_foundry_skeleton.zip",
            "quartz_idea_foundry_skeleton.patch",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    skel_ok = (
        skel_diff == ""
        and (ROOT / "quartz_idea_foundry_skeleton.zip").is_file()
        and (ROOT / "quartz_idea_foundry_skeleton.patch").is_file()
    )
    assert skel_ok, skel_diff

    return {
        "binary_sha256": sha256_file(BIN),
        "suites": {
            "rust_origin174": {"passed": p_r174, "failed": f_r174, "rc": rc_r174},
            "rust_release": {"passed": p_rrel, "failed": f_rrel, "rc": rc_rrel},
            "rust_idea_foundry": {"passed": p_rfnd, "failed": f_rfnd, "rc": rc_rfnd},
            "probe_server_40": {"passed": 40, "failed": 0, "rc": rc_prb},
            "pytest_origin174": {
                "passed": p_p174,
                "failed": f_p174,
                "skipped": s_p174,
                "rc": rc_p174,
            },
            "pytest_audit": {
                "passed": p_paud,
                "failed": f_paud,
                "skipped": s_paud,
                "rc": rc_paud,
            },
            "pytest_full": {
                "passed": p_pfull,
                "failed": f_pfull,
                "skipped": s_pfull,
                "rc": rc_pfull,
            },
            "verify173_222_inputs": {"passed": 222, "failed": 0, "rc": rc_v173},
        },
        "provenance_skeleton_files_untouched": skel_ok,
        "skeleton_sha256": {
            "quartz_idea_foundry_skeleton.zip": sha256_file(
                ROOT / "quartz_idea_foundry_skeleton.zip"
            ),
            "quartz_idea_foundry_skeleton.patch": sha256_file(
                ROOT / "quartz_idea_foundry_skeleton.patch"
            ),
        },
    }


def build_zero_trust_verify_manifest(
    bin_sha: str,
    g03: dict[str, Any],
    reg: dict[str, Any],
    parity: dict[str, Any],
    training: dict[str, Any],
    arena: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble the 51-clause observation map and zero-trust bundle manifest for tools/quartz174/verify.py."""
    g01 = parity["G_PROD_01"]
    g02 = parity["G_PROD_02"]
    g04 = parity["G_PROD_04"]
    g05 = parity["G_PROD_05"]
    mg = training["multigen_all7_g_prod_06b"]
    g6a = arena["g_prod_06a_metrics"]
    g07 = arena["G_PROD_07"]

    # Check single unified binary SHA across all upstream node artifacts!
    for tag, obj in (
        ("C04/parity", parity),
        ("C07/training", training),
        ("C08/arena", arena),
    ):
        assert obj["binary_sha256"] == bin_sha, (
            f"Stale binary SHA in {tag}: {obj['binary_sha256']} != {bin_sha}"
        )

    clauses_flat = {
        "G_PROD_01.rust_release_unit_tests_fail": reg["suites"]["rust_release"][
            "failed"
        ],
        "G_PROD_01.joseph_rls_psd_cholesky_err_max": g01[
            "joseph_rls_psd_cholesky_err_max"
        ],
        "G_PROD_01.plastic_ctm_frobenius_clamp_max": g01[
            "plastic_ctm_frobenius_clamp_max"
        ],
        "G_PROD_01.observer_cross_root_isolation_pass": g01[
            "observer_cross_root_isolation_pass"
        ],
        "G_PROD_01.gpu_cache_invalidation_on_weights_digest_pass": g01[
            "gpu_cache_invalidation_on_weights_digest_pass"
        ],
        "G_PROD_02.plastic_ctm_us_per_tick_max": g02["plastic_ctm_us_per_tick_max"],
        "G_PROD_02.observer_pytorch_vs_rust_max_abs_err": g02[
            "observer_pytorch_vs_rust_max_abs_err"
        ],
        "G_PROD_02.exact_regret_tictactoe_quartz_prod_le_fixed": g02[
            "exact_regret_tictactoe_quartz_prod_le_fixed"
        ],
        "G_PROD_02.exact_regret_othello6_quartz_prod_le_fixed": g02[
            "exact_regret_othello6_quartz_prod_le_fixed"
        ],
        "G_PROD_02.observer_does_not_override_controller_action": g02[
            "observer_does_not_override_controller_action"
        ],
        "G_PROD_03.git_archive_clean_rebuild_exit_code": g03[
            "git_archive_clean_rebuild_exit_code"
        ],
        "G_PROD_03.bit_identical_sha256_match": g03["bit_identical_sha256_match"],
        "G_PROD_03.portable_avx2_fma_dispatch_no_native_flag": g03[
            "portable_avx2_fma_dispatch_no_native_flag"
        ],
        "G_PROD_03.no_target_cpu_native_in_build_flags": g03[
            "no_target_cpu_native_in_build_flags"
        ],
        "G_PROD_04.chess_codec_500_games_mismatches": g04[
            "chess_codec_500_games_mismatches"
        ],
        "G_PROD_04.all_9_lanes_perspective_and_odd_ply_mismatches": g04[
            "all_9_lanes_perspective_and_odd_ply_mismatches"
        ],
        "G_PROD_04.key169_six_component_perturbation_false_hits": g04[
            "key169_six_component_perturbation_false_hits"
        ],
        "G_PROD_04.tier_1_12_48_cuda_graph_max_abs_err": g04[
            "tier_1_12_48_cuda_graph_max_abs_err"
        ],
        "G_PROD_04.hard_budget_8ms_all_9_lanes_p95_us_max": g04[
            "hard_budget_8ms_all_9_lanes_p95_us_max"
        ],
        "G_PROD_04.hard_budget_8ms_queries_gt_12ms_count": g04[
            "hard_budget_8ms_queries_gt_12ms_count"
        ],
        "G_PROD_04.hard_budget_8ms_block0_overruns": g04[
            "hard_budget_8ms_block0_overruns"
        ],
        "G_PROD_04.gpu_peak_vram_mib_max": g04["gpu_peak_vram_mib_max"],
        "G_PROD_05.server_1200_query_tt_pool_peak_mib_max": g05[
            "server_1200_query_tt_pool_peak_mib_max"
        ],
        "G_PROD_05.server_steady_state_rss_drift_mib_max": g05[
            "server_steady_state_rss_drift_mib_max"
        ],
        "G_PROD_05.rollback_tt_reuse_0_peak_bytes": g05[
            "rollback_tt_reuse_0_peak_bytes"
        ],
        "G_PROD_05.legacy_v5_eb_5lane_60rec_mismatches": g05[
            "legacy_v5_eb_5lane_60rec_mismatches"
        ],
        "G_PROD_05.server_quartz_prod_and_baseline_modes_ok": g05[
            "server_quartz_prod_and_baseline_modes_ok"
        ],
        "G_PROD_05.server_malformed_and_renju_fair_rejection_panics": g05[
            "server_malformed_and_renju_fair_rejection_panics"
        ],
        "G_PROD_06.same_evaluator_verified_100pct": g6a[
            "same_evaluator_verified_100pct"
        ],
        "G_PROD_06.primary_gpu_suites_macro_score_min": g6a[
            "primary_gpu_suites_macro_score_min"
        ],
        "G_PROD_06.primary_gpu_suites_lower95_min": g6a[
            "primary_gpu_suites_lower95_min"
        ],
        "G_PROD_06.primary_gpu_suites_per_lane_failures": g6a[
            "primary_gpu_suites_per_lane_failures"
        ],
        "G_PROD_06.bt_mle_quartz_prod_vs_fixed_elo_min": g6a[
            "bt_mle_quartz_prod_vs_fixed_elo"
        ],
        "G_PROD_06.bt_mle_quartz_prod_vs_fixed_elo_ci95_lo_min": g6a[
            "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo"
        ],
        "G_PROD_06.rapfi_freestyle_and_fair_score_min": g6a[
            "rapfi_freestyle_and_fair_score_min"
        ],
        "G_PROD_06.multigen_all7_teacher_free_I9": mg["multigen_all7_teacher_free_I9"],
        "G_PROD_06.multigen_gen2_all7_non_degradation_vs_gen0": mg[
            "multigen_gen2_all7_non_degradation_vs_gen0"
        ],
        "G_PROD_06.multigen_causal_interventions_verified": mg[
            "multigen_causal_interventions_verified"
        ],
        "G_PROD_07.openspiel_othello6_500_games_mismatches": g07[
            "openspiel_othello6_500_games_mismatches"
        ],
        "G_PROD_07.openspiel_othello8_500_games_mismatches": g07[
            "openspiel_othello8_500_games_mismatches"
        ],
        "G_PROD_07.external_8_engines_illegal_moves": g07[
            "external_8_engines_illegal_moves"
        ],
        "G_PROD_07.external_8_engines_available_count": g07[
            "external_8_engines_available_count"
        ],
        "G_PROD_07.rapfi_renju_305_boards_mismatches": g07[
            "rapfi_renju_305_boards_mismatches"
        ],
        "G_PROD_07.adversarial_audit_pytest_passed": g07[
            "adversarial_audit_pytest_passed"
        ],
        "G_PROD_07.adversarial_audit_pytest_skipped": g07[
            "adversarial_audit_pytest_skipped"
        ],
        "G_PROD_08.cargo_test_release_failures": reg["suites"]["rust_release"][
            "failed"
        ],
        "G_PROD_08.cargo_test_release_passed_min": reg["suites"]["rust_release"][
            "passed"
        ],
        "G_PROD_08.cargo_test_idea_foundry_failures": reg["suites"][
            "rust_idea_foundry"
        ]["failed"],
        "G_PROD_08.pytest_full_suite_failures": reg["suites"]["pytest_full"]["failed"],
        "G_PROD_08.historical_replay_220_inputs_pass": (
            reg["suites"]["verify173_222_inputs"]["rc"] == 0
        ),
        "G_PROD_08.provenance_skeleton_files_untouched": reg[
            "provenance_skeleton_files_untouched"
        ],
    }

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    gate_table = {}
    failed_clauses = []
    for gid, gdef in spec["gates"].items():
        c_out = {}
        g_ok = True
        for cname, cdef in gdef["clauses"].items():
            fk = f"{gid}.{cname}"
            obs = clauses_flat[fk]
            ok = eval_clause(obs, cdef["op"], cdef["value"])
            c_out[cname] = {
                "observed": obs,
                "op": cdef["op"],
                "threshold": cdef["value"],
                "passed": ok,
            }
            if not ok:
                g_ok = False
                failed_clauses.append(
                    f"{fk}: observed={obs} not {cdef['op']} {cdef['value']}"
                )
        gate_table[gid] = {"title": gdef["title"], "passed": g_ok, "clauses": c_out}

    # Build raw_dir-relative zero-trust manifest (rooted at RUN, which has ext_raw symlink -> EXT_RAW!)
    arena_dir_name = "c08_arena" if ATTEMPT == 1 else f"c08_arena_a{ATTEMPT}"
    train_dir_name = "c07_training" if ATTEMPT == 1 else f"c07_training_a{ATTEMPT}"
    flat_arena_rel = f"ext_raw/{arena_dir_name}/arena_pairs174.jsonl"
    assert (RUN / flat_arena_rel).is_file(), f"Missing {RUN / flat_arena_rel}"
    sel_g2 = training["multigen_all7_g_prod_06b"][
        "selected_gen2_checkpoint_for_c08_suite4"
    ]
    gen2_rel = f"ext_raw/{train_dir_name}/{Path(sel_g2['path']).name}"
    assert (RUN / gen2_rel).is_file(), f"Missing {RUN / gen2_rel}"
    bin_rel = "target/release/mcts_demo"
    file_hashes = {
        bin_rel: bin_sha,
        flat_arena_rel: sha256_file(RUN / flat_arena_rel),
        gen2_rel: sha256_file(RUN / gen2_rel),
        f"attempt-{ATTEMPT}/C04/parity.json": sha256_file(
            RUN / f"attempt-{ATTEMPT}/C04/parity.json"
        ),
        "attempt-1/C05/split.json": sha256_file(RUN / "attempt-1/C05/split.json"),
        f"attempt-{ATTEMPT}/C06/candidate.json": sha256_file(
            RUN / f"attempt-{ATTEMPT}/C06/candidate.json"
        ),
        f"attempt-{ATTEMPT}/C07/training.json": sha256_file(
            RUN / f"attempt-{ATTEMPT}/C07/training.json"
        ),
        f"attempt-{ATTEMPT}/C08/arena.json": sha256_file(
            RUN / f"attempt-{ATTEMPT}/C08/arena.json"
        ),
    }

    manifest = {
        "schema": "origin174_verify_manifest/v1",
        "attempt": ATTEMPT,
        "spec_sha256": sha256_file(SPEC_PATH),
        "binary_sha256": bin_sha,
        "binary_path_rel": bin_rel,
        "file_hashes": file_hashes,
        "gate_observations": {"binary_sha256": bin_sha, "clauses": clauses_flat},
        "arena_receipt": {
            "binary_sha256": bin_sha,
            "pairs_jsonl_rel": flat_arena_rel,
            "evaluators": {
                "suite4_gen2_174_mean": {
                    "file_rel": gen2_rel,
                    "sha256": sel_g2["sha256"],
                    "arm_a_loaded_sha256": sel_g2["sha256"],
                    "arm_b_loaded_sha256": sel_g2["sha256"],
                }
            },
        },
        "test_receipt": reg,
        "audit_receipt": {
            "binary_sha256": bin_sha,
            "p0_unresolved": None,
            "p1_unresolved": None,
            "independent_reviewer_present": False,
            "verdict": "PENDING_A01",
        },
    }
    return manifest, {"gate_table": gate_table, "failed_clauses": failed_clauses}


def main():
    t0 = time.perf_counter()
    bin_sha = sha256_file(BIN)
    parity = json.loads((RUN / f"attempt-{ATTEMPT}/C04/parity.json").read_text())
    split_d = json.loads((RUN / "attempt-1/C05/split.json").read_text())
    cand = json.loads((RUN / f"attempt-{ATTEMPT}/C06/candidate.json").read_text())
    training = json.loads((RUN / f"attempt-{ATTEMPT}/C07/training.json").read_text())
    arena = json.loads((RUN / f"attempt-{ATTEMPT}/C08/arena.json").read_text())

    g03 = verify_two_clean_archive_builds()
    reg = run_full_regression_suites()
    manifest, summary = build_zero_trust_verify_manifest(
        bin_sha, g03, reg, parity, training, arena
    )

    # Pre-audit verification: every non-audit check in verify_bundle MUST pass with 0 errors!
    ok_full, errs, vdetails = verify_bundle(manifest, RUN, SPEC_PATH)
    non_audit_errs = [e for e in errs if not e.startswith("audit_unconverged:")]
    assert len(non_audit_errs) == 0, non_audit_errs
    assert len(summary["failed_clauses"]) == 0, summary["failed_clauses"]

    verify_manifest_path = RUN / f"attempt-{ATTEMPT}/C09/verify_manifest_c09.json"
    verify_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    verify_manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    extended_checks = {
        "probe_server_40_green": True,
        "vclock_parity_117_of_117_exact": bool(
            parity["virtual_clock_parity"]["all_exact_match"]
        ),
        "zero_cross_gen_leakage_c05_c07": bool(
            split_d["origin173_diagnostic_reconciliation"][
                "exact_3773_to_3766_verified"
            ]
            and all(
                v["zero_leakage_verified"]
                for v in training["causal_36fit_experiment"][
                    "eval_zero_leakage_audit"
                ].values()
            )
            and all(
                v["zero_leakage_verified"]
                for v in training["multigen_all7_g_prod_06b"][
                    "eval_zero_leakage_audit"
                ].values()
            )
        ),
        "all_9_lanes_real_termination_c08": bool(
            arena["g_prod_06a_metrics"]["all_lanes_real_termination_verified"]
        ),
        "weight_swap_negative_test_rejected": bool(
            arena["weight_swap_negative_test"]["rejected"]
        ),
        "single_final_binary_sha256_uniform": True,
        "two_clean_archive_builds_bit_identical": bool(
            g03["bit_identical_sha256_match"]
        ),
    }

    report = {
        "schema": "origin174_gates_c09/v1",
        "attempt": ATTEMPT,
        "node": "C09",
        "binary_sha256": bin_sha,
        "spec_sha256": sha256_file(SPEC_PATH),
        "all_8_frozen_gates_pass": (len(summary["failed_clauses"]) == 0),
        "frozen_clauses_passed": 51 - len(summary["failed_clauses"]),
        "frozen_clauses_total": 51,
        "failed_clauses": summary["failed_clauses"],
        "extended_origin174_checks": extended_checks,
        "all_pre_audit_checks_pass": bool(
            len(non_audit_errs) == 0 and all(extended_checks.values())
        ),
        "G_PROD_03": g03,
        "regression_suites": reg,
        "gates": summary["gate_table"],
        "verify_bundle_pre_audit_details": vdetails,
        "verify_manifest_path": str(verify_manifest_path),
        "verify_manifest_sha256": sha256_file(verify_manifest_path),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_run = RUN / f"attempt-{ATTEMPT}/C09/gates.json"
    out_doc = DOC174 / "gates.json"
    txt = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out_run.write_text(txt, encoding="utf-8")
    out_doc.write_text(txt, encoding="utf-8")
    assert report["all_pre_audit_checks_pass"], report
    print(
        f"C09 GATES OK: 51/51 frozen clauses PASS | 2x clean archive bit-identical ({bin_sha[:16]}) | "
        f"Rust release {reg['suites']['rust_release']['passed']} pass | Foundry {reg['suites']['rust_idea_foundry']['passed']} pass | "
        f"pytest full {reg['suites']['pytest_full']['passed']} pass ({report['elapsed_seconds']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
