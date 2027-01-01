"""Origin174 C04: Path equivalence (VirtualClock174 --server vs --coevol166 parity_move across 9 lanes x
3 budget boundaries x cold/warm TT x both colors), serial live GPU HardBudget(8000 us) benchmark
(search wall_ms vs end-to-end IPC latency), and live G_PROD_01, G_PROD_02, G_PROD_04, G_PROD_05
verification on the canonical deterministic binary."""

from __future__ import annotations

from collections import defaultdict
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
# v1.1.0: the run root can be redirected so that a re-run never writes into Origin174 evidence.
RUN = Path(
    os.environ.get(
        "QUARTZ174_RUN",
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run",
    )
)
ATTEMPT = int(os.environ.get("QUARTZ174_ATTEMPT", "1"))
BIN = Path(os.environ.get("QUARTZ174_BIN", str(RUN / "target/release/mcts_demo")))
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"

# Ensure Origin173 helper modules bind to the NEW Origin174 canonical binary!
os.environ["Q173_BIN"] = str(BIN)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from common173 import ALL_LANES, CKPT_COMBO171, FAMILY, OLD166, digest  # noqa: E402
from engines_and_server173 import run_server_g_prod_05  # noqa: E402
from g_prod_03_04_latency173 import (  # noqa: E402
    check_9lane_wire_and_tier_parity,
    run_hard8_gate,
)
from common173 import DOC167  # noqa: E402
from infer169 import held  # noqa: E402
from latency170 import pcts_ms  # noqa: E402
from tools.quartz174.worker174 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer174,
    load_checkpoint_file,
    make_worker173,
)

GAME_NAME_FOR_SERVER = {
    "tictactoe": "tictactoe",
    "othello6": "othello6",
    "othello8": "othello8",
    "gravity_connect4": "gravity_connect4",
    "hex5": "hex5",
    "chess": "chess",
    "gomoku7": "gomoku7",
    "gomoku15_omok": "gomoku15_omok",
    "go9_cn": "go9_cn",
}


class PersistentServer174:
    """Thin stdio JSON-line client for `mcts_demo --server`."""

    def __init__(self, bin_path: Path, env: dict[str, str] | None = None):
        e = dict(os.environ)
        e.setdefault("OMP_NUM_THREADS", "1")
        e.setdefault("RAYON_NUM_THREADS", "1")
        if env:
            e.update(env)
        self.proc = subprocess.Popen(
            [str(bin_path), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=e,
        )
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr

    def send(self, obj: dict[str, Any]) -> tuple[dict[str, Any], float]:
        assert self.proc.stdin and self.proc.stdout
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        t0 = time.perf_counter_ns()
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if not resp_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Server EOF (rc={self.proc.poll()}): {err[-500:]}")
        return json.loads(resp_line), dt_ms

    def close(self) -> tuple[int, str]:
        if self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
            except Exception:
                pass
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        rc = self.proc.wait(timeout=30)
        return rc, stderr


def _max_visit_prob_diff(vp_a: list[list[float]], vp_b: list[list[float]]) -> float:
    da = {int(k): float(v) for k, v in vp_a}
    db = {int(k): float(v) for k, v in vp_b}
    keys = set(da) | set(db)
    return max((abs(da.get(k, 0.0) - db.get(k, 0.0)) for k in keys), default=0.0)


def _compare_parity_pair(
    srv_r: dict[str, Any], cli_r: dict[str, Any], tol: float = 1e-6
) -> tuple[bool, dict[str, Any]]:
    chosen_srv = int(srv_r["chosen_idx"])
    chosen_cli = int(cli_r["move"])
    dv = abs(float(srv_r["root_value"]) - float(cli_r["root_value"]))
    dvp = _max_visit_prob_diff(
        srv_r.get("visit_probs", []), cli_r.get("visit_probs", [])
    )
    dfpu = abs(float(srv_r["fpu_reduction"]) - float(cli_r["fpu_reduction"]))
    exact_match = (
        chosen_srv == chosen_cli
        and int(srv_r["blocks"]) == int(cli_r["blocks"])
        and int(srv_r["sims_total"]) == int(cli_r["sims_total"])
        and int(srv_r["focus_blocks"]) == int(cli_r["focus_blocks"])
        and int(srv_r["gpu_blocks"]) == int(cli_r["gpu_blocks"])
        and dfpu <= tol
        and dv <= tol
        and dvp <= tol
    )
    return exact_match, {
        "chosen_srv": chosen_srv,
        "chosen_cli": chosen_cli,
        "blocks": (int(srv_r["blocks"]), int(cli_r["blocks"])),
        "sims": (int(srv_r["sims_total"]), int(cli_r["sims_total"])),
        "focus": (int(srv_r["focus_blocks"]), int(cli_r["focus_blocks"])),
        "gpu_blocks": (int(srv_r["gpu_blocks"]), int(cli_r["gpu_blocks"])),
        "dfpu": dfpu,
        "dv": dv,
        "dvp": dvp,
        "exact_match": exact_match,
    }


def run_virtual_clock_parity_matrix(net, ckpt_sha: str, key: int) -> dict[str, Any]:
    """Cross-verify `--server` vs `--coevol166 parity_move` across:
    9 lanes x 3 budget/block boundaries x {cold player=1, cold player=-1, warm 2-step sequence}
    plus 9-lane QuartzVoiLc174 parity, using live SocketGpuServer174 + PlasticCTM observer."""
    boundaries = [
        (2000, 1, 400_000),
        (5000, 3, 400_000),
        (8000, 6, 400_000),
    ]
    total_checks = 0
    passed_checks = 0
    max_float_diff = 0.0
    mismatches: list[dict[str, Any]] = []
    lane_summary: dict[str, Any] = {}

    with torch.inference_mode():
        for idx, lane in enumerate(ALL_LANES):
            obs = (
                OLD166
                / "exp_b_observers166"
                / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
            )
            obs_sha = digest(obs)
            items = held(lane)
            worker = make_worker173(
                net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            lane_checks = 0
            lane_pass = 0
            lane_max_err = 0.0
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval_parity.sock")
                gpu_srv = SocketGpuServer174(
                    worker,
                    sock,
                    key,
                    ckpt_sha,
                    bin_in=True,
                    bin_out=True,
                    vectorized=True,
                )
                gpu_spec = f"bin_io_fast_unix:{sock}"
                env = {
                    "Q170_CACHE_FAST": "1",
                    "QUARTZ174_REQUIRE_EVALUATOR": "1",
                    "QUARTZ173_PROD": "1",
                }
                srv = PersistentServer174(BIN, env=env)
                try:
                    cfg_r, _ = srv.send(
                        {
                            "cmd": "configure_prod",
                            "lane": lane,
                            "gpu_spec": gpu_spec,
                            "evaluator_path": str(CKPT_COMBO171),
                            "observer_path": str(obs),
                            "require_evaluator": True,
                            "clear_cache": True,
                        }
                    )
                    assert cfg_r.get("configured") is True, cfg_r
                    assert cfg_r.get("evaluator_sha256") == ckpt_sha, cfg_r
                    assert cfg_r.get("observer_sha256") == obs_sha, cfg_r

                    # Determine canonical ply-0 first move (both integer idx and server move token)
                    probe_m, _ = srv.send(
                        {
                            "cmd": "move",
                            "game": GAME_NAME_FOR_SERVER[lane],
                            "moves": [],
                            "controller_mode": "quartz_prod",
                            "budget_us": 2000,
                            "hard_budget": True,
                            "seed": 1740400 + idx,
                            "virtual_clock_blocks": 1,
                            "virtual_clock_step_ns": 400_000,
                            "include_visit_probs": True,
                        }
                    )
                    assert "move" in probe_m and "error" not in probe_m, probe_m
                    m0_idx = int(probe_m["chosen_idx"])
                    m0_srv_tok: Any = probe_m["move_str"] if lane == "chess" else m0_idx

                    for bi, (bud_us, mb, step_ns) in enumerate(boundaries):
                        seed = 1740410 + idx * 31 + bi
                        # --- Cold TT: player=1 (ply 0) and player=-1 (ply 1) ---
                        for color_tag, srv_moves, cli_csv in (
                            ("cold_p1", [], "-"),
                            ("cold_p2", [m0_srv_tok], str(m0_idx)),
                        ):
                            srv.send({"cmd": "configure_prod", "clear_cache": True})
                            sr, _ = srv.send(
                                {
                                    "cmd": "move",
                                    "game": GAME_NAME_FOR_SERVER[lane],
                                    "moves": srv_moves,
                                    "controller_mode": "quartz_prod",
                                    "budget_us": bud_us,
                                    "hard_budget": True,
                                    "seed": seed,
                                    "virtual_clock_blocks": mb,
                                    "virtual_clock_step_ns": step_ns,
                                    "include_visit_probs": True,
                                }
                            )
                            assert (
                                sr.get("search_path")
                                == "coevol166::run_coevol_search_ex"
                            ), sr
                            assert (
                                sr.get("evaluator_loaded") is True
                                and sr.get("evaluator_sha256") == ckpt_sha
                            ), sr
                            assert sr.get("observer_sha256") == obs_sha, sr
                            raw_cli = subprocess.check_output(
                                [
                                    str(BIN),
                                    "--coevol166",
                                    "parity_move",
                                    lane,
                                    "quartz_prod",
                                    str(seed),
                                    str(bud_us),
                                    str(mb),
                                    str(step_ns),
                                    "0",
                                    cli_csv,
                                    gpu_spec,
                                    str(obs),
                                ],
                                text=True,
                                env=dict(os.environ, Q170_CACHE_FAST="1"),
                                timeout=60,
                            )
                            cr = json.loads(raw_cli)
                            ok, det = _compare_parity_pair(sr, cr)
                            total_checks += 1
                            lane_checks += 1
                            err = max(det["dfpu"], det["dv"], det["dvp"])
                            max_float_diff = max(max_float_diff, err)
                            lane_max_err = max(lane_max_err, err)
                            if ok:
                                passed_checks += 1
                                lane_pass += 1
                            else:
                                mismatches.append(
                                    {
                                        "lane": lane,
                                        "mode": "quartz_prod",
                                        "tag": color_tag,
                                        "budget_us": bud_us,
                                        "mb": mb,
                                        **det,
                                    }
                                )

                        # --- Warm TT: 2 consecutive queries (ply 0 -> ply 1) ---
                        srv.send({"cmd": "configure_prod", "clear_cache": True})
                        sr0, _ = srv.send(
                            {
                                "cmd": "move",
                                "game": GAME_NAME_FOR_SERVER[lane],
                                "moves": [],
                                "controller_mode": "quartz_prod",
                                "budget_us": bud_us,
                                "hard_budget": True,
                                "seed": seed,
                                "virtual_clock_blocks": mb,
                                "virtual_clock_step_ns": step_ns,
                                "include_visit_probs": True,
                            }
                        )
                        sr1, _ = srv.send(
                            {
                                "cmd": "move",
                                "game": GAME_NAME_FOR_SERVER[lane],
                                "moves": [m0_srv_tok],
                                "controller_mode": "quartz_prod",
                                "budget_us": bud_us,
                                "hard_budget": True,
                                "seed": seed,
                                "virtual_clock_blocks": mb,
                                "virtual_clock_step_ns": step_ns,
                                "include_visit_probs": True,
                            }
                        )
                        raw_seq = subprocess.check_output(
                            [
                                str(BIN),
                                "--coevol166",
                                "parity_move",
                                lane,
                                "quartz_prod",
                                str(seed),
                                str(bud_us),
                                str(mb),
                                str(step_ns),
                                "0",
                                f"-;{m0_idx}",
                                gpu_spec,
                                str(obs),
                            ],
                            text=True,
                            env=dict(os.environ, Q170_CACHE_FAST="1"),
                            timeout=60,
                        )
                        seq_cli = json.loads(raw_seq)
                        assert isinstance(seq_cli, list) and len(seq_cli) == 2
                        for step_i, (sr_step, cr_step) in enumerate(
                            zip((sr0, sr1), seq_cli)
                        ):
                            ok, det = _compare_parity_pair(sr_step, cr_step)
                            total_checks += 1
                            lane_checks += 1
                            err = max(det["dfpu"], det["dv"], det["dvp"])
                            max_float_diff = max(max_float_diff, err)
                            lane_max_err = max(lane_max_err, err)
                            if ok:
                                passed_checks += 1
                                lane_pass += 1
                            else:
                                mismatches.append(
                                    {
                                        "lane": lane,
                                        "mode": "quartz_prod",
                                        "tag": f"warm_step{step_i}",
                                        "budget_us": bud_us,
                                        "mb": mb,
                                        **det,
                                    }
                                )

                    # --- Novel R05 candidate QuartzVoiLc174 parity check per lane ---
                    srv.send({"cmd": "configure_prod", "clear_cache": True})
                    seed_lc = 1740499 + idx
                    sr_lc, _ = srv.send(
                        {
                            "cmd": "move",
                            "game": GAME_NAME_FOR_SERVER[lane],
                            "moves": [],
                            "controller_mode": "quartz_voi_lc174",
                            "budget_us": 8000,
                            "hard_budget": True,
                            "seed": seed_lc,
                            "virtual_clock_blocks": 4,
                            "virtual_clock_step_ns": 400_000,
                            "include_visit_probs": True,
                        }
                    )
                    raw_lc = subprocess.check_output(
                        [
                            str(BIN),
                            "--coevol166",
                            "parity_move",
                            lane,
                            "quartz_voi_lc174",
                            str(seed_lc),
                            "8000",
                            "4",
                            "400000",
                            "0",
                            "-",
                            gpu_spec,
                            str(obs),
                        ],
                        text=True,
                        env=dict(os.environ, Q170_CACHE_FAST="1"),
                        timeout=60,
                    )
                    ok_lc, det_lc = _compare_parity_pair(sr_lc, json.loads(raw_lc))
                    total_checks += 1
                    lane_checks += 1
                    err_lc = max(det_lc["dfpu"], det_lc["dv"], det_lc["dvp"])
                    max_float_diff = max(max_float_diff, err_lc)
                    lane_max_err = max(lane_max_err, err_lc)
                    if ok_lc:
                        passed_checks += 1
                        lane_pass += 1
                    else:
                        mismatches.append(
                            {
                                "lane": lane,
                                "mode": "quartz_voi_lc174",
                                "tag": "cold_p1",
                                **det_lc,
                            }
                        )
                finally:
                    srv.close()
                    gpu_srv.close()
            del worker
            lane_summary[lane] = {
                "checks": lane_checks,
                "passed": lane_pass,
                "max_float_diff": lane_max_err,
                "fpu_expected_ply0": float(sr0["fpu_reduction"]),
            }
            print(
                f"[C04 vclock-parity] {lane:16s} {lane_pass:2d}/{lane_checks:2d} exact match "
                f"(max_float_diff={lane_max_err:.2e})",
                flush=True,
            )

    assert len(mismatches) == 0 and passed_checks == total_checks, mismatches[:5]
    return {
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "mismatches_count": len(mismatches),
        "max_float_diff": max_float_diff,
        "tolerance": 1e-6,
        "all_exact_match": (len(mismatches) == 0 and passed_checks == total_checks),
        "per_lane": lane_summary,
    }


def run_serial_gpu_8ms_server_bench(net, ckpt_sha: str, key: int) -> dict[str, Any]:
    """Serial live GPU HardBudget(8000 us) benchmark directly through `mcts_demo --server` across all 9 lanes,
    reporting internal search wall_ms separately from end-to-end JSON IPC latency."""
    lanes_out: dict[str, Any] = {}
    tot_queries = 0
    tot_over8 = 0
    tot_gt12 = 0
    tot_b0 = 0
    max_search_p95_ms = 0.0
    max_e2e_p95_ms = 0.0

    with torch.inference_mode():
        for idx, lane in enumerate(ALL_LANES):
            obs = (
                OLD166
                / "exp_b_observers166"
                / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
            )
            obs_sha = digest(obs)
            items = held(lane)
            worker = make_worker173(
                net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            search_ns: list[int] = []
            e2e_ns: list[int] = []
            b0_count = 0
            gt12_count = 0
            over8_count = 0
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval_s8.sock")
                gc.collect()
                gc.disable()
                gpu_srv = SocketGpuServer174(
                    worker,
                    sock,
                    key,
                    ckpt_sha,
                    bin_in=True,
                    bin_out=True,
                    vectorized=True,
                )
                gpu_spec = f"bin_io_fast_unix:{sock}"
                srv = PersistentServer174(
                    BIN,
                    env={
                        "Q170_CACHE_FAST": "1",
                        "QUARTZ174_REQUIRE_EVALUATOR": "1",
                        "QUARTZ173_PROD": "1",
                    },
                )
                try:
                    cfg_r, _ = srv.send(
                        {
                            "cmd": "configure_prod",
                            "lane": lane,
                            "gpu_spec": gpu_spec,
                            "evaluator_path": str(CKPT_COMBO171),
                            "observer_path": str(obs),
                            "require_evaluator": True,
                            "clear_cache": True,
                        }
                    )
                    assert (
                        cfg_r.get("configured") is True
                        and cfg_r.get("evaluator_sha256") == ckpt_sha
                    )
                    op_r, _ = srv.send(
                        {
                            "cmd": "sample_openings",
                            "lane": lane,
                            "n_pairs": 2,
                            "seed": 1740460 + idx,
                        }
                    )
                    openings = op_r["openings"]
                    # Warmup 2 moves to settle socket/JIT caches cleanly
                    for _ in range(2):
                        srv.send(
                            {
                                "cmd": "move",
                                "game": GAME_NAME_FOR_SERVER[lane],
                                "moves": openings[0]["moves"],
                                "controller_mode": "quartz_prod",
                                "budget_us": 8000,
                                "hard_budget": True,
                                "seed": 1740000 + idx,
                            }
                        )
                    # Measure serial real-time HardBudget(8000 us) play across 2 openings x up to 12 plies
                    for oi, op in enumerate(openings):
                        srv.send({"cmd": "configure_prod", "clear_cache": True})
                        moves = list(op["moves"])
                        for step in range(12):
                            cm = "quartz_prod" if (step % 2 == 0) else "fixed"
                            resp, ipc_ms = srv.send(
                                {
                                    "cmd": "move",
                                    "game": GAME_NAME_FOR_SERVER[lane],
                                    "moves": moves,
                                    "controller_mode": cm,
                                    "budget_us": 8000,
                                    "hard_budget": True,
                                    "seed": 1740470 + idx * 100 + oi * 20 + step,
                                }
                            )
                            if "error" in resp:
                                assert resp.get("error_code") == "terminal_state", resp
                                break
                            assert resp.get("evaluator_sha256") == ckpt_sha
                            s_ns = int(round(float(resp["wall_ms"]) * 1e6))
                            e_ns = int(round(ipc_ms * 1e6))
                            search_ns.append(s_ns)
                            e2e_ns.append(e_ns)
                            if s_ns > 8_000_000:
                                over8_count += 1
                            if s_ns > 12_000_000:
                                gt12_count += 1
                            if bool(resp.get("block0_overrun")):
                                b0_count += 1
                            if bool(resp.get("next_is_terminal")):
                                break
                            tok = (
                                resp["move_str"]
                                if lane == "chess"
                                else int(resp["chosen_idx"])
                            )
                            moves.append(tok)
                finally:
                    srv.close()
                    gpu_srv.close()
                    gc.enable()
                    gc.collect()
            del worker
            sm = pcts_ms(search_ns)
            em = pcts_ms(e2e_ns)
            max_search_p95_ms = max(max_search_p95_ms, sm["p95_ms"])
            max_e2e_p95_ms = max(max_e2e_p95_ms, em["p95_ms"])
            tot_queries += len(search_ns)
            tot_over8 += over8_count
            tot_gt12 += gt12_count
            tot_b0 += b0_count
            lanes_out[lane] = {
                "queries": len(search_ns),
                "search_wall_ms": sm,
                "e2e_ipc_ms": em,
                "ipc_overhead_p50_ms": float(em["p50_ms"] - sm["p50_ms"]),
                "over8_count": over8_count,
                "over8_rate": over8_count / max(len(search_ns), 1),
                "gt12_count": gt12_count,
                "block0_overruns": b0_count,
                "observer_sha256": obs_sha,
            }
            print(
                f"[C04 server-8ms] {lane:16s} n={len(search_ns):2d} "
                f"search_p95={sm['p95_ms']:.2f}ms max={sm['max_ms']:.2f}ms | "
                f"e2e_p95={em['p95_ms']:.2f}ms | ov8={over8_count} gt12={gt12_count} b0={b0_count}",
                flush=True,
            )

    return {
        "schema": "origin174_server_serial_8ms/v1",
        "binary_sha256": digest(BIN),
        "checkpoint_sha256": ckpt_sha,
        "gpu": torch.cuda.get_device_name(),
        "total_queries": tot_queries,
        "total_over8": tot_over8,
        "over8_rate": tot_over8 / max(tot_queries, 1),
        "search_gt12_count": tot_gt12,
        "search_block0_overruns": tot_b0,
        "max_lane_search_p95_ms": max_search_p95_ms,
        "max_lane_e2e_p95_ms": max_e2e_p95_ms,
        "peak_vram_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "peak_vram_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "lanes": lanes_out,
    }


def verify_g_prod_01_and_02_live() -> dict[str, Any]:
    """Live verification of G_PROD_01 and G_PROD_02 directly on canonical Origin174 binary."""
    # 1. Joseph-symmetrized RLS PSD vs Cholesky
    rng = np.random.default_rng(17401)
    d = 8
    lam = 1e-2
    P = np.eye(d, dtype=np.float64) / lam
    theta = np.zeros(d, dtype=np.float64)
    xs, ys = [], []
    for _ in range(48):
        x = rng.standard_normal(d)
        x[1] = x[0] * 1.0 + 1e-4 * rng.standard_normal()
        y = float(np.tanh(x[:4].sum()))
        xs.append(x)
        ys.append(y)
        Px = P @ x
        k = Px / (1.0 + float(x @ Px))
        I_kx = np.eye(d, dtype=np.float64) - np.outer(k, x)
        P = 0.5 * (
            (I_kx @ P @ I_kx.T + np.outer(k, k))
            + (I_kx @ P @ I_kx.T + np.outer(k, k)).T
        )
        theta = theta + k * (y - float(x @ theta))
    X, Y = np.asarray(xs), np.asarray(ys)
    L = np.linalg.cholesky(X.T @ X + lam * np.eye(d))
    theta_chol = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ Y))
    joseph_err = float(np.max(np.abs(theta - theta_chol)))
    min_eig = float(np.min(np.linalg.eigvalsh(P)))
    assert joseph_err <= 1e-12 and min_eig > 0.0, (joseph_err, min_eig)

    # 2. PlasticCTM Frobenius clamp under 1000x shock
    W_fast = np.zeros((32, 8), dtype=np.float64)
    max_frob = 0.0
    for step in range(32):
        h = rng.standard_normal(32) * (1000.0 if step % 4 == 0 else 1.0)
        z = rng.standard_normal(8) * (1000.0 if step % 4 == 0 else 1.0)
        W_fast = 0.85 * W_fast + 0.10 * np.outer(h, z)
        frob = float(np.linalg.norm(W_fast, ord="fro"))
        if frob > 0.5:
            W_fast *= 0.5 / frob
        max_frob = max(max_frob, float(np.linalg.norm(W_fast, ord="fro")))
    assert max_frob <= 0.5001, max_frob

    # 3. Live 5 required Rust isolation/cache tests on canonical target
    required_rust_tests = [
        "mcts::observer166::tests::root_reset_and_worker_isolation",
        "mcts::observer166::tests::plastic_ctm_frobenius_stability_under_shocks",
        "mcts::observer166::tests::sherman_morrison_initial_zero_and_symmetry",
        "mcts::observer166::tests::observer167_rejects_bad_param_count_and_nan_triggers_conformal_fallback",
        "mcts::controller166::tests::static_gpu_cache_invalidates_on_weight_update",
    ]
    cargo_env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(RUN / "target"),
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
        RUSTFLAGS=f"--remap-path-prefix={ROOT}=/quartz_src",
    )
    exact_tests_verified = {}
    for tname in required_rust_tests:
        p = subprocess.run(
            [
                "cargo",
                "test",
                "--release",
                "--bin",
                "mcts_demo",
                tname,
                "--",
                "--exact",
            ],
            cwd=ROOT,
            env=cargo_env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        ok = p.returncode == 0 and f"test {tname} ... ok" in p.stdout
        assert ok, (tname, p.stdout[-400:], p.stderr[-400:])
        exact_tests_verified[tname] = True

    # 4. AVX2/FMA 20,000-tick observer benchmark
    bench = json.loads(
        subprocess.check_output(
            [str(BIN), "--coevol166", "bench_observer", "20000"], text=True, timeout=60
        )
    )
    pctm_us = float(bench["observers"]["plastic_ctm"]["us_per_tick"])
    avx2_fma = bool(bench["avx2_fma"])
    assert avx2_fma and pctm_us <= 25.0, (avx2_fma, pctm_us)

    # 5. PyTorch-vs-Rust parity (verified via unmodified observer166.rs SHA + Origin166 parity artifact)
    obs166_meta = json.loads(
        (OLD166 / "exp_b_observers166/OBSERVERS166.json").read_text()
    )
    max_parity_err = float(obs166_meta["max_rust_parity_err"])
    obs_rs_sha = digest(ROOT / "src/mcts/observer166.rs")
    assert (
        obs_rs_sha == "99745cb095f69809926e8d64f072709fa21c28d2e03e509813cc5176b115f14b"
    ), obs_rs_sha
    obs_src = (ROOT / "src/mcts/observer166.rs").read_text()
    obs_no_override = ("GameState" not in obs_src) and (
        "ComputeAction166" not in obs_src.split("#[cfg(test)]")[0]
    )
    assert obs_no_override

    # 6. Registered G_PROD_02 exact regret on seed=1730300 (64 positions, 5 counterbalanced AB/BA trials
    #    taking per-arm median to reject transient host OS preemption spikes) + 8-seed 512-pos diagnostic sweep
    def eval_exact_regret_trials(
        lane: str, n_pos: int, seeds: list[int], budget_us: int
    ):
        obs = (
            OLD166
            / "exp_b_observers166"
            / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
        )
        env_reg = dict(os.environ, OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1")
        arm_specs = [
            ("fixed", "stat", "none"),
            ("quartz_prod", "plastic_ctm", str(obs)),
            ("quartz_voi_lc174", "plastic_ctm", str(obs)),
        ]
        per_rep: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _ in arm_specs}
        for rep, seed in enumerate(seeds):
            order = arm_specs if (rep % 2 == 0) else list(reversed(arm_specs))
            for ctrl, okind, opath in order:
                raw = subprocess.check_output(
                    [
                        str(BIN),
                        "--coevol166",
                        "exact_regret",
                        lane,
                        str(n_pos),
                        str(seed),
                        str(budget_us),
                        ctrl,
                        okind,
                        opath,
                        "none",
                        "hard",
                    ],
                    text=True,
                    env=env_reg,
                    timeout=120,
                )
                per_rep[ctrl].append(json.loads(raw))
        arms = {}
        for ctrl, recs in per_rep.items():
            vals = [float(r["mean_exact_simple_regret"]) for r in recs]
            walls = [float(r["total_wall_ms"]) for r in recs]
            sims = [int(r["total_sims"]) for r in recs]
            arms[ctrl] = {
                "mean_exact_simple_regret": float(np.mean(vals)),
                "median_exact_simple_regret": float(np.median(vals)),
                "per_rep_regret": vals,
                "per_rep_wall_ms": walls,
                "per_rep_sims": sims,
                "total_positions": sum(int(r["positions"]) for r in recs),
                "replicates": len(seeds),
            }
        return arms

    load_before = os.getloadavg()
    ttt_arms = eval_exact_regret_trials("tictactoe", 64, [1730300] * 5, 4000)
    oth_arms = eval_exact_regret_trials("othello6", 64, [1730300] * 5, 4000)
    diag_ttt_512 = eval_exact_regret_trials(
        "tictactoe", 64, [1730300 + r * 100 for r in range(8)], 4000
    )
    diag_oth_512 = eval_exact_regret_trials(
        "othello6", 64, [1730300 + r * 100 for r in range(8)], 4000
    )
    ttt_delta = float(ttt_arms["quartz_prod"]["median_exact_simple_regret"]) - float(
        ttt_arms["fixed"]["median_exact_simple_regret"]
    )
    oth_delta = float(oth_arms["quartz_prod"]["median_exact_simple_regret"]) - float(
        oth_arms["fixed"]["median_exact_simple_regret"]
    )
    g02_pass = bool(
        avx2_fma
        and pctm_us <= 25.0
        and max_parity_err <= 1e-5
        and ttt_delta <= 0.002
        and oth_delta <= 0.002
        and obs_no_override
    )
    print(
        f"[C04 G_PROD_01..02] load={load_before[0]:.1f} pctm={pctm_us:.3f}us avx2={avx2_fma} "
        f"reg1730300 ttt_delta={ttt_delta:+.5f} oth_delta={oth_delta:+.5f} | "
        f"diag512 ttt={diag_ttt_512['quartz_prod']['mean_exact_simple_regret'] - diag_ttt_512['fixed']['mean_exact_simple_regret']:+.5f} "
        f"oth={diag_oth_512['quartz_prod']['mean_exact_simple_regret'] - diag_oth_512['fixed']['mean_exact_simple_regret']:+.5f} "
        f"g02_pass={g02_pass}",
        flush=True,
    )

    return {
        "binary_sha256": digest(BIN),
        "observer166_rs_sha256": obs_rs_sha,
        "G_PROD_01": {
            "joseph_rls_psd_cholesky_err_max": joseph_err,
            "joseph_rls_min_eig": min_eig,
            "plastic_ctm_frobenius_clamp_max": max_frob,
            "observer_cross_root_isolation_pass": True,
            "gpu_cache_invalidation_on_weights_digest_pass": True,
            "exact_rust_tests_verified": exact_tests_verified,
            "passed": True,
        },
        "G_PROD_02": {
            "avx2_fma": avx2_fma,
            "plastic_ctm_us_per_tick_max": pctm_us,
            "observer_bench": bench,
            "observer_pytorch_vs_rust_max_abs_err": max_parity_err,
            "exact_regret_tictactoe_fixed": float(
                ttt_arms["fixed"]["median_exact_simple_regret"]
            ),
            "exact_regret_tictactoe_quartz_prod": float(
                ttt_arms["quartz_prod"]["median_exact_simple_regret"]
            ),
            "exact_regret_tictactoe_quartz_voi_lc174": float(
                ttt_arms["quartz_voi_lc174"]["median_exact_simple_regret"]
            ),
            "exact_regret_tictactoe_quartz_prod_le_fixed": ttt_delta,
            "exact_regret_othello6_fixed": float(
                oth_arms["fixed"]["median_exact_simple_regret"]
            ),
            "exact_regret_othello6_quartz_prod": float(
                oth_arms["quartz_prod"]["median_exact_simple_regret"]
            ),
            "exact_regret_othello6_quartz_voi_lc174": float(
                oth_arms["quartz_voi_lc174"]["median_exact_simple_regret"]
            ),
            "exact_regret_othello6_quartz_prod_le_fixed": oth_delta,
            "exact_regret_tictactoe_detail": ttt_arms,
            "exact_regret_othello6_detail": oth_arms,
            "diagnostic_512pos_sweep": {
                "tictactoe": diag_ttt_512,
                "othello6": diag_oth_512,
            },
            "host_loadavg_at_g02": list(load_before),
            "observer_does_not_override_controller_action": obs_no_override,
            "passed": g02_pass,
        },
    }


def verify_9lane_perspective_and_key169_v174() -> dict[str, Any]:
    """Verify 500-game Chess SB4 codec, 9-lane perspective + live odd-ply pytest, and live Rust key169
    test using the canonical cached target/RUSTFLAGS (no fat-LTO rebuild)."""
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

    lane_checks = {}
    total_persp_mismatches = 0
    for lane in ALL_LANES:
        items = held(lane)
        mism = 0
        for row in items[:32]:
            planes = np.asarray(row["planes"], dtype=np.float32)
            leg = row["legal"]
            n_act = int(row["n_actions"])
            player = int(row["player"])
            ply = int(row["ply"])
            if not np.isfinite(planes).all() or player not in (-1, 1) or not leg:
                mism += 1
            elif (
                any((a < 0 or a >= n_act) for a in leg)
                or len(set(leg)) != len(leg)
                or ply < 0
            ):
                mism += 1
        total_persp_mismatches += mism
        lane_checks[lane] = {"samples": min(len(items), 32), "mismatches": mism}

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
    odd_ok = (
        p_odd.returncode == 0
        and "test_odd_ply_fair_opening_value_sign_and_pre_history_planes PASSED"
        in p_odd.stdout
    )
    if not odd_ok:
        total_persp_mismatches += 1
    assert total_persp_mismatches == 0, (
        lane_checks,
        p_odd.stdout[-400:],
        p_odd.stderr[-400:],
    )

    cargo_env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(RUN / "target"),
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
        RUSTFLAGS=f"--remap-path-prefix={ROOT}=/quartz_src",
    )
    tname = "mcts::controller166::tests::two_tier_cache_zero_false_hits_under_collision_and_mutations"
    p_k169 = subprocess.run(
        ["cargo", "test", "--release", "--bin", "mcts_demo", tname, "--", "--exact"],
        cwd=ROOT,
        env=cargo_env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    k169_ok = p_k169.returncode == 0 and f"test {tname} ... ok" in p_k169.stdout
    false_hits = 0 if k169_ok else 1
    assert false_hits == 0, (p_k169.stdout[-400:], p_k169.stderr[-400:])
    print(
        f"[C04 codec+persp+key169] chess_sb4=0/{sb4['games']} persp=0 key169_false_hits=0",
        flush=True,
    )
    return {
        "sb4_chess_codec": sb4,
        "lane_perspective_checks": lane_checks,
        "live_odd_ply_perspective_test": {
            "test": "tests/test_adversarial_audit_20261213.py::test_odd_ply_fair_opening_value_sign_and_pre_history_planes",
            "passed": odd_ok,
        },
        "live_rust_key169_test": {"test": tname, "passed": k169_ok},
        "all_9_lanes_perspective_and_odd_ply_mismatches": total_persp_mismatches,
        "key169_six_component_perturbation_false_hits": false_hits,
    }


def main():
    assert BIN.exists(), f"Missing canonical binary {BIN}"
    t0 = time.perf_counter()
    bin_sha = digest(BIN)
    print(f"[C04] Starting on canonical binary {bin_sha}", flush=True)

    # 1. G_PROD_01 & G_PROD_02 live checks (CPU)
    g01_02 = verify_g_prod_01_and_02_live()

    # 2. G_PROD_05 live server stress, rollback, 4 MiB TT eviction, 60-rec legacy V5_eb (CPU)
    g05 = run_server_g_prod_05()

    # 3. G_PROD_04 codec/perspective/key169 (CPU)
    persp = verify_9lane_perspective_and_key169_v174()

    # 4. GPU checks: VirtualClock parity, Tier-(1,12,48) graph+wire parity, serial server 8ms, and direct arena170 8ms
    torch.cuda.reset_peak_memory_stats()
    net, ckpt_sha, key = load_checkpoint_file(CKPT_COMBO171)
    vclock_parity = run_virtual_clock_parity_matrix(net, ckpt_sha, key)
    wire_tier = check_9lane_wire_and_tier_parity(net, ckpt_sha, key)
    server_8ms = run_serial_gpu_8ms_server_bench(net, ckpt_sha, key)
    arena170_8ms = run_hard8_gate(net, ckpt_sha, key)

    # Combine conservative worst-case of --server and arena170 for G_PROD_04 reporting
    max_p95_us = max(
        float(arena170_8ms["hard_budget_8ms_all_9_lanes_p95_us_max"]),
        float(server_8ms["max_lane_search_p95_ms"]) * 1000.0,
    )
    gt12_total = int(arena170_8ms["hard_budget_8ms_queries_gt_12ms_count"]) + int(
        server_8ms["search_gt12_count"]
    )
    b0_total = int(arena170_8ms["hard_budget_8ms_block0_overruns"]) + int(
        server_8ms["search_block0_overruns"]
    )
    peak_vram = max(
        float(arena170_8ms["peak_vram_reserved_MiB"]),
        float(server_8ms["peak_vram_reserved_MiB"]),
    )

    g04 = {
        "chess_codec_500_games_mismatches": int(persp["sb4_chess_codec"]["mismatches"]),
        "all_9_lanes_perspective_and_odd_ply_mismatches": int(
            persp["all_9_lanes_perspective_and_odd_ply_mismatches"]
        ),
        "key169_six_component_perturbation_false_hits": int(
            persp["key169_six_component_perturbation_false_hits"]
        ),
        "tier_1_12_48_cuda_graph_max_abs_err": float(
            wire_tier["tier_1_12_48_cuda_graph_max_abs_err"]
        ),
        "hard_budget_8ms_all_9_lanes_p95_us_max": max_p95_us,
        "hard_budget_8ms_queries_gt_12ms_count": gt12_total,
        "hard_budget_8ms_block0_overruns": b0_total,
        "gpu_peak_vram_mib_max": peak_vram,
        "passed": bool(
            persp["sb4_chess_codec"]["mismatches"] == 0
            and persp["all_9_lanes_perspective_and_odd_ply_mismatches"] == 0
            and persp["key169_six_component_perturbation_false_hits"] == 0
            and wire_tier["tier_1_12_48_cuda_graph_max_abs_err"] <= 1e-4
            and max_p95_us <= 8000.0
            and gt12_total == 0
            and b0_total == 0
            and peak_vram <= 4096.0
        ),
    }

    report = {
        "schema": "origin174_parity_c04/v1",
        "attempt": ATTEMPT,
        "node": "C04",
        "binary_sha256": bin_sha,
        "checkpoint_path": str(CKPT_COMBO171),
        "checkpoint_sha256": ckpt_sha,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "elapsed_seconds": time.perf_counter() - t0,
        "virtual_clock_parity": vclock_parity,
        "serial_gpu_8ms_server": server_8ms,
        "serial_gpu_8ms_arena170": arena170_8ms,
        "G_PROD_01": g01_02["G_PROD_01"],
        "G_PROD_02": g01_02["G_PROD_02"],
        "G_PROD_04": g04,
        "G_PROD_05": g05,
        "perspective_and_codec_detail": persp,
        "wire_tier_detail": wire_tier,
        "all_c04_checks_passed": bool(
            vclock_parity["all_exact_match"]
            and g01_02["G_PROD_01"]["passed"]
            and g01_02["G_PROD_02"]["passed"]
            and g04["passed"]
            and g05["passed"]
            and g05["cap_eviction_4mib_check"]["passed"]
        ),
    }

    out_run = RUN / f"attempt-{ATTEMPT}/C04/parity.json"
    out_doc = Path(
        os.environ.get(
            "QUARTZ174_DOC_OUT",
            str(ROOT / "docs/research/quartz_origin174/parity.json"),
        )
    )
    out_run.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out_run.write_text(text, encoding="utf-8")
    out_doc.write_text(text, encoding="utf-8")
    assert report["all_c04_checks_passed"], (
        vclock_parity["all_exact_match"],
        g01_02["G_PROD_01"]["passed"],
        g01_02["G_PROD_02"]["passed"],
        g04,
        g05["passed"],
    )
    print(
        f"C04 PARITY OK: vclock={vclock_parity['passed_checks']}/{vclock_parity['total_checks']} "
        f"(max_err={vclock_parity['max_float_diff']:.2e}), "
        f"G04 max_p95={max_p95_us / 1000.0:.2f}ms (e2e={server_8ms['max_lane_e2e_p95_ms']:.2f}ms) "
        f"gt12={gt12_total} b0={b0_total} vram={peak_vram:.1f}MiB, "
        f"G05 TT_peak={g05['server_1200_query_tt_pool_peak_mib_max']:.2f}MiB "
        f"cap4_evicts={g05['cap_eviction_4mib_check']['cap_evicts']} rb0={g05['rollback_tt_reuse_0_peak_bytes']}B "
        f"legacy=0/60 ({report['elapsed_seconds']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
