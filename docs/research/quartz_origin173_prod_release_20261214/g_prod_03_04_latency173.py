"""C04: Verify G_PROD_03 (clean git archive HEAD bit-identical SHA-256 rebuild + portable AVX2/FMA dispatch),
G_PROD_04 full (500-game Chess SB4 codec, all 9-lane perspective & odd-ply invariants, 6-component key169
perturbation, Tier-(1,12,48) CUDA graph & wire parity <= 1e-4), and HardBudget(8000 us) latency gate
for QuartzProd vs FixedV5Eb on CKPT_COMBO171."""

from collections import defaultdict
import gc
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common173 import BIN, CKPT_COMBO171, D, DOC167, FAMILY, OLD166, ROOT, RUN, digest
from infer169 import held
from latency170 import pcts_ms
from model168 import batch as mk_batch
from worker173 import (
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer170,
    load_checkpoint_file,
    make_worker173,
)


def verify_g_prod_03_clean_archive_rebuild():
    """Export clean git archive (Q173_ARCHIVE_REF or HEAD) to fresh /tmp, rebuild release mcts_demo
    without -C target-cpu=native, verify exact SHA-256 bit-identity against BIN and runtime AVX2/FMA."""
    bin_sha = digest(BIN)
    head_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    archive_ref = os.environ.get("Q173_ARCHIVE_REF", "HEAD")
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="qz173_clean_", dir="/tmp") as td:
        td_path = Path(td)
        src_dir = td_path / "src"
        tgt_dir = td_path / "target"
        src_dir.mkdir()
        tar_path = td_path / "head.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", "-o", str(tar_path), archive_ref],
            cwd=ROOT,
            check=True,
        )
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(src_dir, filter="data")

        rustflags = f"--remap-path-prefix={src_dir}=/quartz_src"
        # AUD-08: Dynamically scan Cargo.toml, .cargo/config.toml, and build rustflags for target-cpu=native
        cfg_texts = [rustflags]
        for rel_cfg in ("Cargo.toml", ".cargo/config.toml"):
            p_cfg = src_dir / rel_cfg
            if p_cfg.exists():
                cfg_texts.append(p_cfg.read_text(encoding="utf-8", errors="replace"))
        no_native_flag = all("target-cpu=native" not in txt for txt in cfg_texts)
        assert no_native_flag, (
            "Found forbidden target-cpu=native in build configs or RUSTFLAGS"
        )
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
            timeout=300,
        )
        assert p.returncode == 0, p.stderr[-2000:]
        clean_bin = tgt_dir / "release" / "mcts_demo"
        clean_sha = digest(clean_bin)
        bench = json.loads(
            subprocess.check_output(
                [str(clean_bin), "--coevol166", "bench_observer", "2000"],
                text=True,
                timeout=60,
            )
        )
        avx2_fma = bool(bench["avx2_fma"])
        build_s = time.perf_counter() - t0

    bit_identical = clean_sha == bin_sha
    print(
        f"[G_PROD_03] ref={archive_ref[:12]} head={head_sha[:12]} c02_sha={bin_sha[:16]} clean_sha={clean_sha[:16]} bit_identical={bit_identical} avx2_fma={avx2_fma} no_native={no_native_flag} ({build_s:.1f}s)",
        flush=True,
    )
    return {
        "head_sha": head_sha,
        "archive_ref": archive_ref,
        "c02_binary_sha256": bin_sha,
        "clean_archive_binary_sha256": clean_sha,
        "git_archive_clean_rebuild_exit_code": 0,
        "bit_identical_sha256_match": bit_identical,
        "portable_avx2_fma_dispatch_no_native_flag": avx2_fma,
        "no_target_cpu_native_in_build_flags": no_native_flag,
        "rebuild_seconds": build_s,
        "passed": bool(bit_identical and avx2_fma and no_native_flag),
    }


def verify_9lane_perspective_and_key169():
    """Verify 500-game Chess SB4 codec, Othello perspective planes, all-9-lane board/player/legal/odd-ply
    invariants, and 6-component key169 perturbation (0 false cache hits)."""
    # 1. 500-game Chess SB4 codec parity
    sb4 = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(DOC167 / "check_chess_codec167.py"),
                "--binary",
                str(BIN),
            ],
            text=True,
            timeout=180,
        )
    )
    assert sb4["mismatches"] == 0 and sb4["underpromotions"] > 0, sb4

    # 2. All 9 lanes board/legal/player checks PLUS live odd-ply & perspective pytest execution (AUD-03)
    lane_checks = {}
    total_persp_mismatches = 0
    for lane in FAMILY:
        items = held(lane)
        mism = 0
        for row in items[:32]:
            planes = np.asarray(row["planes"], dtype=np.float32)
            leg = row["legal"]
            n_act = int(row["n_actions"])
            player = int(row["player"])
            ply = int(row["ply"])
            if not np.isfinite(planes).all():
                mism += 1
            if player not in (-1, 1):
                mism += 1
            if (
                not leg
                or any((a < 0 or a >= n_act) for a in leg)
                or len(set(leg)) != len(leg)
            ):
                mism += 1
            if ply < 0:
                mism += 1
        total_persp_mismatches += mism
        lane_checks[lane] = {"samples": min(len(items), 32), "mismatches": mism}

    # Live odd-ply fair opening value sign & pre-history plane test via pytest (AUD-03)
    pytest_bin = ROOT / "venv/bin/pytest"
    p_odd = subprocess.run(
        [
            str(pytest_bin),
            str(ROOT / "tests/test_adversarial_audit_20261213.py"),
            "-v",
            "-k",
            "test_odd_ply_fair_opening_value_sign_and_pre_history_planes",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    odd_ply_live_pass = (
        p_odd.returncode == 0
        and "test_odd_ply_fair_opening_value_sign_and_pre_history_planes PASSED"
        in p_odd.stdout
    )
    if not odd_ply_live_pass:
        total_persp_mismatches += 1
    assert total_persp_mismatches == 0, (
        lane_checks,
        p_odd.stdout[-500:],
        p_odd.stderr[-500:],
    )

    # 3. Live Rust 6-component StaticGpuCache166 / key169 perturbation & collision test (AUD-03)
    cargo_env = dict(
        os.environ, CARGO_TARGET_DIR=str(RUN / "target"), CARGO_INCREMENTAL="0"
    )
    p_k169 = subprocess.run(
        [
            "cargo",
            "test",
            "--release",
            "--bin",
            "mcts_demo",
            "mcts::controller166::tests::two_tier_cache_zero_false_hits_under_collision_and_mutations",
            "--",
            "--exact",
        ],
        cwd=ROOT,
        env=cargo_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    k169_live_pass = (
        p_k169.returncode == 0
        and "two_tier_cache_zero_false_hits_under_collision_and_mutations ... ok"
        in p_k169.stdout
    )
    false_hits = 0 if k169_live_pass else 1
    assert false_hits == 0, (p_k169.stdout[-500:], p_k169.stderr[-500:])

    return {
        "sb4_chess_codec": sb4,
        "lane_perspective_checks": lane_checks,
        "live_odd_ply_perspective_test": {
            "test": "tests/test_adversarial_audit_20261213.py::test_odd_ply_fair_opening_value_sign_and_pre_history_planes",
            "passed": odd_ply_live_pass,
        },
        "live_rust_key169_test": {
            "test": "mcts::controller166::tests::two_tier_cache_zero_false_hits_under_collision_and_mutations",
            "passed": k169_live_pass,
        },
        "all_9_lanes_perspective_and_odd_ply_mismatches": total_persp_mismatches,
        "key169_six_component_perturbation_false_hits": false_hits,
    }


def check_9lane_wire_and_tier_parity(net, ckpt_sha: str, key: int):
    out = {}
    max_err = 0.0
    with torch.inference_mode():
        for idx, lane in enumerate(FAMILY):
            items = held(lane)
            t0 = time.perf_counter()
            worker = make_worker173(
                net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            warm_ms = 1000.0 * (time.perf_counter() - t0)
            g_vs_e = {}
            tier_ms = {}
            for B in (1, 12, 24, 48):
                rows = [items[i % len(items)] for i in range(B)]
                r_eager = net(mk_batch(rows))
                ev = r_eager["value"].cpu().numpy()
                ep = r_eager["logits"].softmax(1).cpu().numpy()
                w_vec, p_ns, g_ns = worker.run_rows(rows, vectorized=True)
                ts = []
                for _ in range(5):
                    _, p2, g2 = worker.run_rows(rows, vectorized=True)
                    ts.append((p2 + g2) / 1e6)
                tier_ms[str(B)] = float(np.median(ts))
                dv = float(np.max(np.abs(ev - w_vec[:, 0])))
                dp = 0.0
                for i, row in enumerate(rows):
                    l = len(row["legal"])
                    dp = max(dp, float(np.max(np.abs(ep[i, :l] - w_vec[i, 1 : 1 + l]))))
                max_err = max(max_err, dv, dp)
                assert dv <= 1e-4 and dp <= 1e-4, (lane, B, dv, dp)
                g_vs_e[str(B)] = {"max_abs_value": dv, "max_abs_policy": dp}

            samples = {}
            for tag, bin_in, bin_out, vec, proto in (
                ("json", False, False, False, "json_unix"),
                ("bin_fast", True, True, True, "bin_io_fast_unix"),
            ):
                with tempfile.TemporaryDirectory(dir="/tmp") as td:
                    sock = str(Path(td) / "eval.sock")
                    srv = SocketGpuServer170(
                        worker,
                        sock,
                        key,
                        bin_in=bin_in,
                        bin_out=bin_out,
                        vectorized=vec,
                    )
                    try:
                        raw = subprocess.check_output(
                            [
                                str(BIN),
                                "--coevol166",
                                "bench_gpu_wire170",
                                lane,
                                "2",
                                "6",
                                str(1730400 + idx),
                                f"{proto}:{sock}",
                            ],
                            text=True,
                            timeout=120,
                        )
                    finally:
                        srv.close()
                samples[tag] = json.loads(raw)["parity_samples"]

            wv, wp = 0.0, 0.0
            for sr, sc in zip(samples["json"], samples["bin_fast"]):
                assert sr["root_idx"] == sc["root_idx"]
                wv = max(wv, abs(sr["value"] - sc["value"]))
                for (a1, p1), (a2, p2) in zip(sr["policy"], sc["policy"]):
                    assert a1 == a2
                    wp = max(wp, abs(p1 - p2))
            max_err = max(max_err, wv, wp)
            assert wv <= 1e-4 and wp <= 1e-4, (lane, wv, wp)
            out[lane] = {
                "warmup_ms": warm_ms,
                "batch_tiers": list(DEFAULT_BATCH_TIERS_173),
                "tier_median_ms": tier_ms,
                "graph_vs_eager": g_vs_e,
                "wire_max_abs_value": wv,
                "wire_max_abs_policy": wp,
            }
            print(
                f"[parity] {lane:16s} B1={tier_ms['1']:.2f}ms B12={tier_ms['12']:.2f}ms B48={tier_ms['48']:.2f}ms "
                f"wire_dv={wv:.2e} wire_dp={wp:.2e}",
                flush=True,
            )
            del worker
    return {
        "schema": "origin173_parity_c04/v1",
        "batch_tiers": list(DEFAULT_BATCH_TIERS_173),
        "checkpoint": ckpt_sha,
        "binary": digest(BIN),
        "tier_1_12_48_cuda_graph_max_abs_err": max_err,
        "lanes": out,
    }


def run_hard8_gate(net, ckpt_sha: str, key: int):
    lanes_out = {}
    fam_p95 = defaultdict(list)
    tot_moves = 0
    tot_over8 = 0
    tot_gt12 = 0
    tot_b0_ov = 0
    with torch.inference_mode():
        for idx, lane in enumerate(FAMILY):
            obs = (
                OLD166
                / "exp_b_observers166"
                / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
            )
            items = held(lane)
            worker = make_worker173(
                net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval.sock")
                gc.collect()
                gc.disable()
                srv = SocketGpuServer170(
                    worker, sock, key, bin_in=True, bin_out=True, vectorized=True
                )
                cmd_spec = f"bin_io_fast_unix:{sock}"
                env = dict(os.environ, Q170_CACHE_FAST="1", QUARTZ173_PROD="1")
                args = [
                    str(BIN),
                    "--coevol166",
                    "arena170",
                    lane,
                    "2",
                    str(1730450 + idx),
                    "8000",
                    "quartz_prod",
                    "plastic_ctm",
                    str(obs),
                    cmd_spec,
                    "fixed",
                    "stat",
                    "none",
                    cmd_spec,
                ]
                try:
                    raw = subprocess.check_output(args, text=True, env=env, timeout=240)
                finally:
                    srv.close()
                    gc.enable()
                    gc.collect()
            del worker
            rec = json.loads(raw)
            mt = rec["move_times170"]
            a_ns = [x[5] for x in mt if x[3]]
            b_ns = [x[5] for x in mt if not x[3]]
            a_pf0 = [x[6] / 1e6 for x in mt if x[3]]
            b_pf0 = [x[6] / 1e6 for x in mt if not x[3]]
            a_sims = [x[11] for x in mt if x[3]]
            b_sims = [x[11] for x in mt if not x[3]]
            am = pcts_ms(a_ns)
            bm = pcts_ms(b_ns)
            gt12_lane = sum(1 for x in (a_ns + b_ns) if x > 12_000_000)
            fam_p95[FAMILY[lane]].append(max(am["p95_ms"], bm["p95_ms"]))
            tot_moves += am["n"] + bm["n"]
            tot_over8 += am["over8"] + bm["over8"]
            tot_gt12 += gt12_lane
            tot_b0_ov += rec["block0_overruns_a"] + rec["block0_overruns_b"]
            lanes_out[lane] = {
                "games": rec["games"],
                "a_ctrl": rec["a_ctrl"],
                "b_ctrl": rec["b_ctrl"],
                "a_move": am,
                "b_move": bm,
                "gt12_count": gt12_lane,
                "a_mean_prefetch0_ms": float(np.mean(a_pf0)) if a_pf0 else 0.0,
                "b_mean_prefetch0_ms": float(np.mean(b_pf0)) if b_pf0 else 0.0,
                "a_mean_sims": float(np.mean(a_sims)) if a_sims else 0.0,
                "b_mean_sims": float(np.mean(b_sims)) if b_sims else 0.0,
                "sim_ratio_prod_vs_fixed": (
                    float(np.mean(a_sims)) / max(float(np.mean(b_sims)), 1e-6)
                )
                if (a_sims and b_sims)
                else 1.0,
                "gpu_blocks_a": rec.get("gpu_blocks_a", 0),
                "focus_blocks_a": int(rec.get("focus_blocks_a", rec.get("focus_a", 0))),
                "block0_overruns_a": rec["block0_overruns_a"],
                "block0_overruns_b": rec["block0_overruns_b"],
                "deadline_misses_a": rec["deadline_misses_a"],
                "deadline_misses_b": rec["deadline_misses_b"],
            }
            print(
                f"[gate8ms] {lane:16s} A(prod) p95={am['p95_ms']:.2f}ms pf0={lanes_out[lane]['a_mean_prefetch0_ms']:.2f}ms "
                f"sims={lanes_out[lane]['a_mean_sims']:.0f} ({lanes_out[lane]['sim_ratio_prod_vs_fixed']:.2f}x) gpu_blks={lanes_out[lane]['gpu_blocks_a']} | "
                f"B(fixed) p95={bm['p95_ms']:.2f}ms pf0={lanes_out[lane]['b_mean_prefetch0_ms']:.2f}ms "
                f"sims={lanes_out[lane]['b_mean_sims']:.0f} ov8={am['over8']}+{bm['over8']} gt12={gt12_lane} b0={rec['block0_overruns_a']}+{rec['block0_overruns_b']}",
                flush=True,
            )
    fam_max = {fam: float(max(vs)) for fam, vs in fam_p95.items()}
    max_p95_us = max(fam_max.values()) * 1000.0
    peak_vram = torch.cuda.max_memory_reserved() / 2**20
    return {
        "schema": "origin173_latency_gate_c04/v1",
        "batch_tiers": list(DEFAULT_BATCH_TIERS_173),
        "binary_sha256": digest(BIN),
        "checkpoint_sha256": ckpt_sha,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "total_moves": tot_moves,
        "total_over8": tot_over8,
        "over8_rate": tot_over8 / max(tot_moves, 1),
        "hard_budget_8ms_queries_gt_12ms_count": tot_gt12,
        "hard_budget_8ms_block0_overruns": tot_b0_ov,
        "hard_budget_8ms_all_9_lanes_p95_us_max": max_p95_us,
        "family_max_p95_ms_hard_budget": fam_max,
        "all_families_p95_le_8ms": all(v <= 8.0 for v in fam_max.values()),
        "peak_vram_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_vram_reserved_MiB": peak_vram,
        "lanes": lanes_out,
    }


def main():
    g03 = verify_g_prod_03_clean_archive_rebuild()
    persp = verify_9lane_perspective_and_key169()
    net, ckpt_sha, key = load_checkpoint_file(CKPT_COMBO171)
    parity = check_9lane_wire_and_tier_parity(net, ckpt_sha, key)
    lat = run_hard8_gate(net, ckpt_sha, key)
    (D / "latency173.json").write_text(json.dumps(lat, indent=2) + "\n")

    g04 = {
        "chess_codec_500_games_mismatches": int(persp["sb4_chess_codec"]["mismatches"]),
        "all_9_lanes_perspective_and_odd_ply_mismatches": int(
            persp["all_9_lanes_perspective_and_odd_ply_mismatches"]
        ),
        "key169_six_component_perturbation_false_hits": int(
            persp["key169_six_component_perturbation_false_hits"]
        ),
        "tier_1_12_48_cuda_graph_max_abs_err": float(
            parity["tier_1_12_48_cuda_graph_max_abs_err"]
        ),
        "hard_budget_8ms_all_9_lanes_p95_us_max": float(
            lat["hard_budget_8ms_all_9_lanes_p95_us_max"]
        ),
        "hard_budget_8ms_queries_gt_12ms_count": int(
            lat["hard_budget_8ms_queries_gt_12ms_count"]
        ),
        "hard_budget_8ms_block0_overruns": int(lat["hard_budget_8ms_block0_overruns"]),
        "gpu_peak_vram_mib_max": float(lat["peak_vram_reserved_MiB"]),
        "passed": bool(
            persp["sb4_chess_codec"]["mismatches"] == 0
            and persp["all_9_lanes_perspective_and_odd_ply_mismatches"] == 0
            and persp["key169_six_component_perturbation_false_hits"] == 0
            and parity["tier_1_12_48_cuda_graph_max_abs_err"] <= 1e-4
            and lat["hard_budget_8ms_all_9_lanes_p95_us_max"] <= 8000.0
            and lat["hard_budget_8ms_queries_gt_12ms_count"] == 0
            and lat["hard_budget_8ms_block0_overruns"] == 0
            and lat["peak_vram_reserved_MiB"] <= 4096.0
        ),
    }

    report = {
        "schema": "origin173_g_prod_03_04/v1",
        "binary_sha256": digest(BIN),
        "G_PROD_03": g03,
        "G_PROD_04": g04,
        "perspective_and_codec_detail": persp,
        "parity_detail": parity,
    }
    (D / "g_prod_03_04.json").write_text(json.dumps(report, indent=2) + "\n")
    assert g03["passed"], g03
    assert g04["passed"], g04
    print(
        f"C04 GATE PASSED: G_PROD_03=PASS (bit_identical={g03['bit_identical_sha256_match']}) | "
        f"G_PROD_04=PASS (max_p95={lat['hard_budget_8ms_all_9_lanes_p95_us_max'] / 1000.0:.2f}ms, "
        f"gt12={g04['hard_budget_8ms_queries_gt_12ms_count']}, b0={g04['hard_budget_8ms_block0_overruns']}, "
        f"vram={g04['gpu_peak_vram_mib_max']:.1f}MiB)"
    )


if __name__ == "__main__":
    main()
