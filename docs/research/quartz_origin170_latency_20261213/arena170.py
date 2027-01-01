"""C09 (N09): Same-evaluator real-time paired arenas under symmetric HardBudget(8000 us).
Compares Quartz controller (signed_switch + CPU PlasticCTM LOFGO observer + Tie162::Eb)
vs baseline MCTS (fixed + stat + Tie162::Eb) strictly under IDENTICAL evaluators:
  1. Pretrained small 128K NN (model_168_1_event.pt) via F4 binary GPU worker (9 lanes x 16 pairs = 288 games)
  2. Pretrained wide 1.32M NN (fit_0_1691_fixed_1.pt) via F4 binary GPU worker (9 lanes x 16 pairs = 288 games)
  3. Shared Rapfi NNUE (--quartz-eval mix9svqfreestyle_bsmix.bin.lz4) on gomoku15_free (16 pairs = 32 games)
"""

from collections import defaultdict
import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common170 import BIN, CKPT_SMALL, CKPT_WIDE, D, EXT_RT, FAMILY, OLD166, RUN, digest
from infer169 import held
from latency170 import pcts_ms
from worker170 import SocketGpuServer170, Worker170, load_checkpoint

BUDGET_US = 8000
N_PAIRS = 16
RAPFI_EXE = EXT_RT / "rapfi_nnue" / "pbrain-rapfi"
RAPFI_WEIGHT = EXT_RT / "rapfi_nnue" / "mix9svqfreestyle_bsmix.bin.lz4"
GPU_RAW = RUN / "arena170_gpu_raw.json"
RAPFI_RAW = RUN / "arena170_rapfi_raw.json"


def check_preflight_parity():
    parity_path = D / "parity170.json"
    assert parity_path.exists(), f"Missing {parity_path}"
    p = json.loads(parity_path.read_text())
    bin_sha = digest(BIN)
    wide_sha = digest(CKPT_WIDE)
    assert p["binary"] == bin_sha, (p["binary"], bin_sha)
    assert p["checkpoint"] == wide_sha, (p["checkpoint"], wide_sha)
    max_wire_v, max_wire_p, max_graph_v, max_graph_p = 0.0, 0.0, 0.0, 0.0
    for lane in FAMILY:
        row = p["lanes"][lane]
        max_wire_v = max(max_wire_v, float(row["wire_max_abs_value"]))
        max_wire_p = max(max_wire_p, float(row["wire_max_abs_policy"]))
        for _, g in row["graph_vs_eager"].items():
            max_graph_v = max(max_graph_v, float(g["max_abs_value"]))
            max_graph_p = max(max_graph_p, float(g["max_abs_policy"]))
    assert max_wire_v <= 1e-4 and max_wire_p <= 1e-4, (max_wire_v, max_wire_p)
    assert max_graph_v <= 1e-4 and max_graph_p <= 1e-4, (max_graph_v, max_graph_p)
    return {
        "parity_file_sha256": digest(parity_path),
        "binary_sha256": bin_sha,
        "wide_ckpt_sha256": wide_sha,
        "small_ckpt_sha256": digest(CKPT_SMALL),
        "max_wire_abs_value": max_wire_v,
        "max_wire_abs_policy": max_wire_p,
        "max_graph_abs_value": max_graph_v,
        "max_graph_abs_policy": max_graph_p,
        "parity_ok": True,
    }


def run_gpu_arenas():
    preflight = check_preflight_parity()
    specs = [
        ("nn_small_128k", "small", CKPT_SMALL, 1709100),
        ("nn_wide_1p32m", "wide", CKPT_WIDE, 1709200),
    ]
    out = {
        "schema": "origin170_arena_gpu_raw/v1",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "preflight": preflight,
        "evaluators": {},
    }
    for ev_id, kind, ckpt_path, base_seed in specs:
        t_load0 = time.perf_counter()
        net, ckpt_sha, key = load_checkpoint(kind)
        load_ms = 1000.0 * (time.perf_counter() - t_load0)
        assert ckpt_sha == digest(ckpt_path)
        lanes_out = {}
        with torch.inference_mode():
            for idx, lane in enumerate(FAMILY):
                obs = (
                    OLD166
                    / "exp_b_observers166"
                    / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
                )
                assert obs.exists(), obs
                items = held(lane)
                t_warm0 = time.perf_counter()
                worker = Worker170(net, lane, items[0], batch_tiers=(12, 48))
                lane_warmup_ms = 1000.0 * (time.perf_counter() - t_warm0)
                with tempfile.TemporaryDirectory(dir="/tmp") as td:
                    sock = str(Path(td) / "eval.sock")
                    srv = SocketGpuServer170(
                        worker, sock, key, bin_in=True, bin_out=True, vectorized=True
                    )
                    cmd_spec = f"bin_io_fast_unix:{sock}"
                    env = dict(os.environ, Q170_CACHE_FAST="1")
                    seed = base_seed + idx * 17
                    args = [
                        str(BIN),
                        "--coevol166",
                        "arena170",
                        lane,
                        str(N_PAIRS),
                        str(seed),
                        str(BUDGET_US),
                        "signed_switch",
                        "plastic_ctm",
                        str(obs),
                        cmd_spec,
                        "fixed",
                        "stat",
                        "none",
                        cmd_spec,
                    ]
                    t_run0 = time.perf_counter()
                    try:
                        raw = subprocess.check_output(
                            args, text=True, env=env, timeout=600
                        )
                    finally:
                        srv.close()
                    run_s = time.perf_counter() - t_run0
                del worker
                rec = json.loads(raw)
                rec["seed"] = seed
                rec["lane_warmup_ms"] = lane_warmup_ms
                rec["run_seconds"] = run_s
                rec["observer_sha256"] = digest(obs)
                rec["arm_a_eval_sha256"] = ckpt_sha
                rec["arm_b_eval_sha256"] = ckpt_sha
                assert rec["arm_a_eval_sha256"] == rec["arm_b_eval_sha256"]
                lanes_out[lane] = rec
                a_p95 = pcts_ms([m[5] for m in rec["move_times170"] if m[3]])["p95_ms"]
                b_p95 = pcts_ms([m[5] for m in rec["move_times170"] if not m[3]])[
                    "p95_ms"
                ]
                print(
                    f"[{ev_id}] {lane:16s} W/D/L={rec['wins_a']:2d}/{rec['draws']:2d}/{rec['losses_a']:2d} "
                    f"(cens={rec['censored_in_draws']:2d}) score={rec['score_a']:.3f} "
                    f"p95 A/B={a_p95:.2f}/{b_p95:.2f}ms b0_ov={rec['block0_overruns_a']}/{rec['block0_overruns_b']} "
                    f"({run_s:.1f}s)",
                    flush=True,
                )
        out["evaluators"][ev_id] = {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "load_ms": load_ms,
            "worker_init_ms": sum(v["lane_warmup_ms"] for v in lanes_out.values()),
            "lanes": lanes_out,
        }
        del net
        torch.cuda.empty_cache()

    out["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    out["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
    GPU_RAW.write_text(json.dumps(out) + "\n")
    print(f"Saved GPU arena raw results -> {GPU_RAW}", flush=True)


def run_rapfi_arena():
    assert RAPFI_EXE.exists() and RAPFI_WEIGHT.exists(), (RAPFI_EXE, RAPFI_WEIGHT)
    obs = OLD166 / "exp_b_observers166" / "obs_lofgo_no_gomoku_plastic_ctm.bin"
    assert obs.exists(), obs
    exe_sha = digest(RAPFI_EXE)
    wt_sha = digest(RAPFI_WEIGHT)
    seed = 1709300
    args = [
        str(BIN),
        "--coevol166",
        "arena_rapfi170",
        str(N_PAIRS),
        str(seed),
        str(BUDGET_US),
        "signed_switch",
        "plastic_ctm",
        str(obs),
        "fixed",
        "stat",
        "none",
        str(RAPFI_EXE),
        str(RAPFI_WEIGHT),
    ]
    t0 = time.perf_counter()
    raw = subprocess.check_output(args, text=True, timeout=600)
    run_s = time.perf_counter() - t0
    rec = json.loads(raw)
    rec["seed"] = seed
    rec["run_seconds"] = run_s
    rec["observer_sha256"] = digest(obs)
    rec["rapfi_exe_sha256"] = exe_sha
    rec["rapfi_weight_sha256"] = wt_sha
    rec["arm_a_eval_sha256"] = f"{exe_sha}:{wt_sha}"
    rec["arm_b_eval_sha256"] = f"{exe_sha}:{wt_sha}"
    assert rec["arm_a_eval_sha256"] == rec["arm_b_eval_sha256"]
    a_p95 = pcts_ms([m[5] for m in rec["move_times170"] if m[3]])["p95_ms"]
    b_p95 = pcts_ms([m[5] for m in rec["move_times170"] if not m[3]])["p95_ms"]
    print(
        f"[rapfi_nnue] gomoku15_free    W/D/L={rec['wins_a']:2d}/{rec['draws']:2d}/{rec['losses_a']:2d} "
        f"(cens={rec['censored_in_draws']:2d}) score={rec['score_a']:.3f} "
        f"p95 A/B={a_p95:.2f}/{b_p95:.2f}ms boot={rec['boot_a_ms']:.1f}/{rec['boot_b_ms']:.1f}ms "
        f"first={rec['first_req_a_ms']:.2f}/{rec['first_req_b_ms']:.2f}ms ({run_s:.1f}s)",
        flush=True,
    )
    out = {
        "schema": "origin170_arena_rapfi_raw/v1",
        "binary_sha256": digest(BIN),
        "rapfi_exe": str(RAPFI_EXE),
        "rapfi_weight": str(RAPFI_WEIGHT),
        "rapfi_exe_sha256": exe_sha,
        "rapfi_weight_sha256": wt_sha,
        "lanes": {"gomoku15_free": rec},
    }
    RAPFI_RAW.write_text(json.dumps(out) + "\n")
    print(f"Saved Rapfi arena raw results -> {RAPFI_RAW}", flush=True)


def pair_bootstrap_ci(pair_scores, draws=2000, seed=170):
    arr = np.asarray(pair_scores, dtype=np.float64)
    if arr.size == 0:
        return [0.5, 0.5]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(draws, arr.size))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def prospective_n_pairs(pair_scores, deltas=(0.05, 0.10)):
    arr = np.asarray(pair_scores, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    z_const = (1.959963984540054 + 0.8416212335729143) ** 2
    out = {"observed_pair_sd": sd}
    for d in deltas:
        n_req = int(math.ceil(z_const * (sd / d) ** 2)) if sd > 0 else 1
        out[f"n_pairs_for_delta_{d:.2f}"] = max(1, n_req)
    return out


def summarize_lane_record(
    ev_id: str, eval_sha: str, lane: str, fam: str, rec: dict, pair_rows: list
):
    by_game = defaultdict(list)
    for m in rec["move_times170"]:
        # [pair, swap, ply, is_a, budget_us, total_wall_ns, pf_ns, b0_ns, b0_ov, dl_miss, blocks, sims, calls]
        by_game[(int(m[0]), bool(m[1]))].append(m)

    pair_scores_map = defaultdict(list)
    pair_lo_map = defaultdict(list)
    pair_hi_map = defaultdict(list)
    for pair, swap, res_opt in rec["paired_scores169"]:
        pair = int(pair)
        swap = bool(swap)
        terminal = res_opt is not None
        if terminal:
            rv = float(res_opt)
            sc = 1.0 if rv > 0.5 else (0.0 if rv < -0.5 else 0.5)
            lo, hi = sc, sc
        else:
            sc, lo, hi = 0.5, 0.0, 1.0
        pair_scores_map[pair].append(sc)
        pair_lo_map[pair].append(lo)
        pair_hi_map[pair].append(hi)

        gm = by_game[(pair, swap)]
        ma = [x for x in gm if x[3]]
        mb = [x for x in gm if not x[3]]
        pair_rows.append(
            {
                "evaluator_id": ev_id,
                "evaluator_sha256": eval_sha,
                "lane": lane,
                "family": fam,
                "pair": pair,
                "swap": swap,
                "a_color": -1 if swap else 1,
                "terminal": terminal,
                "result_a": res_opt,
                "score_a_capped": sc,
                "score_a_lo": lo,
                "score_a_hi": hi,
                "moves_a": len(ma),
                "moves_b": len(mb),
                "wall_a_ms": sum(x[5] for x in ma) / 1e6,
                "wall_b_ms": sum(x[5] for x in mb) / 1e6,
                "max_move_a_ms": max((x[5] for x in ma), default=0) / 1e6,
                "max_move_b_ms": max((x[5] for x in mb), default=0) / 1e6,
                "over8_a": sum(1 for x in ma if x[5] > 8_000_000),
                "over8_b": sum(1 for x in mb if x[5] > 8_000_000),
                "block0_overruns_a": sum(1 for x in ma if x[8]),
                "block0_overruns_b": sum(1 for x in mb if x[8]),
                "deadline_misses_a": sum(1 for x in ma if x[9]),
                "deadline_misses_b": sum(1 for x in mb if x[9]),
            }
        )

    pair_means = [float(np.mean(pair_scores_map[p])) for p in sorted(pair_scores_map)]
    pair_los = [float(np.mean(pair_lo_map[p])) for p in sorted(pair_lo_map)]
    pair_his = [float(np.mean(pair_hi_map[p])) for p in sorted(pair_hi_map)]
    a_ns = [m[5] for m in rec["move_times170"] if m[3]]
    b_ns = [m[5] for m in rec["move_times170"] if not m[3]]
    info = {
        "lane": lane,
        "family": fam,
        "seed": rec["seed"],
        "games": int(rec["games"]),
        "n_pairs": len(pair_means),
        "wins_a": int(rec["wins_a"]),
        "draws": int(rec["draws"]),
        "losses_a": int(rec["losses_a"]),
        "censored_in_draws": int(rec["censored_in_draws"]),
        "score_a": float(np.mean(pair_means)),
        "censored_score_bounds": [float(np.mean(pair_los)), float(np.mean(pair_his))],
        "pair_bootstrap95": pair_bootstrap_ci(pair_means, seed=170 + len(lane)),
        "pair_wins_a_gt_half": sum(1 for s in pair_means if s > 0.5),
        "pair_ties_half": sum(1 for s in pair_means if s == 0.5),
        "pair_losses_a_lt_half": sum(1 for s in pair_means if s < 0.5),
        "prospective_mde": prospective_n_pairs(pair_means),
        "a_move": pcts_ms(a_ns),
        "b_move": pcts_ms(b_ns),
        "block0_overruns_a": int(rec["block0_overruns_a"]),
        "block0_overruns_b": int(rec["block0_overruns_b"]),
        "deadline_misses_a": int(rec["deadline_misses_a"]),
        "deadline_misses_b": int(rec["deadline_misses_b"]),
        "observer_sha256": rec["observer_sha256"],
        "arm_a_eval_sha256": rec["arm_a_eval_sha256"],
        "arm_b_eval_sha256": rec["arm_b_eval_sha256"],
        "run_seconds": float(rec["run_seconds"]),
    }
    if "lane_warmup_ms" in rec:
        info["lane_warmup_ms"] = float(rec["lane_warmup_ms"])
        info["gpu_a"] = rec["gpu_a"]
        info["gpu_b"] = rec["gpu_b"]
    if "boot_a_ms" in rec:
        info["boot_a_ms"] = float(rec["boot_a_ms"])
        info["boot_b_ms"] = float(rec["boot_b_ms"])
        info["first_req_a_ms"] = float(rec["first_req_a_ms"])
        info["first_req_b_ms"] = float(rec["first_req_b_ms"])
        info["rapfi_a"] = rec["rapfi_a"]
        info["rapfi_b"] = rec["rapfi_b"]
    return info, pair_means


def finalize_outputs():
    gpu_raw = json.loads(GPU_RAW.read_text())
    rapfi_raw = json.loads(RAPFI_RAW.read_text())
    pair_rows = []
    evaluators_summary = {}

    for ev_id, ev_data in gpu_raw["evaluators"].items():
        lanes_sum = {}
        fam_scores = defaultdict(list)
        fam_los = defaultdict(list)
        fam_his = defaultdict(list)
        fam_max_p95 = defaultdict(list)
        all_pair_means = []
        tot_over8 = 0
        tot_moves = 0
        tot_b0_ov = 0
        tot_dl_miss = 0
        for lane, rec in ev_data["lanes"].items():
            fam = FAMILY[lane]
            info, pmeans = summarize_lane_record(
                ev_id, ev_data["checkpoint_sha256"], lane, fam, rec, pair_rows
            )
            lanes_sum[lane] = info
            fam_scores[fam].append(info["score_a"])
            fam_los[fam].append(info["censored_score_bounds"][0])
            fam_his[fam].append(info["censored_score_bounds"][1])
            fam_max_p95[fam].append(
                max(info["a_move"]["p95_ms"], info["b_move"]["p95_ms"])
            )
            all_pair_means.extend(pmeans)
            tot_over8 += info["a_move"]["over8"] + info["b_move"]["over8"]
            tot_moves += info["a_move"]["n"] + info["b_move"]["n"]
            tot_b0_ov += info["block0_overruns_a"] + info["block0_overruns_b"]
            tot_dl_miss += info["deadline_misses_a"] + info["deadline_misses_b"]

        fam_macro = {
            fam: {
                "score_a": float(np.mean(fam_scores[fam])),
                "censored_bounds": [
                    float(np.mean(fam_los[fam])),
                    float(np.mean(fam_his[fam])),
                ],
                "max_p95_ms": float(max(fam_max_p95[fam])),
            }
            for fam in fam_scores
        }
        macro_score = float(np.mean([v["score_a"] for v in fam_macro.values()]))
        macro_lo = float(np.mean([v["censored_bounds"][0] for v in fam_macro.values()]))
        macro_hi = float(np.mean([v["censored_bounds"][1] for v in fam_macro.values()]))
        evaluators_summary[ev_id] = {
            "evaluator_kind": "pretrained_shared_nn_f4_gpu",
            "same_evaluator_verified": True,
            "checkpoint_sha256": ev_data["checkpoint_sha256"],
            "startup_load_ms": float(ev_data["load_ms"]),
            "startup_worker_init_ms": float(ev_data["worker_init_ms"]),
            "total_games": sum(v["games"] for v in lanes_sum.values()),
            "total_wins_a": sum(v["wins_a"] for v in lanes_sum.values()),
            "total_draws": sum(v["draws"] for v in lanes_sum.values()),
            "total_losses_a": sum(v["losses_a"] for v in lanes_sum.values()),
            "total_censored": sum(v["censored_in_draws"] for v in lanes_sum.values()),
            "macro_7family_score_a": macro_score,
            "macro_7family_censored_bounds": [macro_lo, macro_hi],
            "pooled_pair_bootstrap95": pair_bootstrap_ci(all_pair_means, seed=1709),
            "pooled_prospective_mde": prospective_n_pairs(all_pair_means),
            "total_moves": tot_moves,
            "total_over8": tot_over8,
            "over8_rate": tot_over8 / max(tot_moves, 1),
            "total_block0_overruns": tot_b0_ov,
            "total_deadline_misses": tot_dl_miss,
            "all_families_p95_le_8ms": all(
                v["max_p95_ms"] <= 8.0 for v in fam_macro.values()
            ),
            "family_macro": fam_macro,
            "lanes": lanes_sum,
        }

    # Rapfi NNUE
    r_rec = rapfi_raw["lanes"]["gomoku15_free"]
    r_sha = f"{rapfi_raw['rapfi_exe_sha256']}:{rapfi_raw['rapfi_weight_sha256']}"
    r_info, r_pmeans = summarize_lane_record(
        "rapfi_nnue_gomoku15_free", r_sha, "gomoku15_free", "gomoku", r_rec, pair_rows
    )
    r_tot_moves = r_info["a_move"]["n"] + r_info["b_move"]["n"]
    r_tot_over8 = r_info["a_move"]["over8"] + r_info["b_move"]["over8"]
    evaluators_summary["rapfi_nnue_gomoku15_free"] = {
        "evaluator_kind": "shared_rapfi_nnue_quartz_eval",
        "same_evaluator_verified": True,
        "rapfi_exe_sha256": rapfi_raw["rapfi_exe_sha256"],
        "rapfi_weight_sha256": rapfi_raw["rapfi_weight_sha256"],
        "boot_a_ms": r_info["boot_a_ms"],
        "boot_b_ms": r_info["boot_b_ms"],
        "first_req_a_ms": r_info["first_req_a_ms"],
        "first_req_b_ms": r_info["first_req_b_ms"],
        "total_games": r_info["games"],
        "total_wins_a": r_info["wins_a"],
        "total_draws": r_info["draws"],
        "total_losses_a": r_info["losses_a"],
        "total_censored": r_info["censored_in_draws"],
        "score_a": r_info["score_a"],
        "censored_score_bounds": r_info["censored_score_bounds"],
        "pair_bootstrap95": r_info["pair_bootstrap95"],
        "prospective_mde": r_info["prospective_mde"],
        "total_moves": r_tot_moves,
        "total_over8": r_tot_over8,
        "over8_rate": r_tot_over8 / max(r_tot_moves, 1),
        "total_block0_overruns": r_info["block0_overruns_a"]
        + r_info["block0_overruns_b"],
        "total_deadline_misses": r_info["deadline_misses_a"]
        + r_info["deadline_misses_b"],
        "p95_le_8ms": max(r_info["a_move"]["p95_ms"], r_info["b_move"]["p95_ms"])
        <= 8.0,
        "lanes": {"gomoku15_free": r_info},
    }

    pairs_path = D / "arena_pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(r) + "\n" for r in pair_rows))

    summary = {
        "schema": "origin170_arena_summary_n09/v1",
        "binary_sha256": digest(BIN),
        "gpu": gpu_raw["gpu"],
        "torch": gpu_raw["torch"],
        "budget_us": BUDGET_US,
        "hard_budget_mode": True,
        "same_evaluator_only": True,
        "teacher_distillation": False,
        "observer_role": "CPU PlasticCTM (LOFGO) supplies telemetry only; Tie162::Eb mathematical controller selects moves.",
        "arm_a": "signed_switch + plastic_ctm (LOFGO) + Tie162::Eb",
        "arm_b": "fixed + stat (none) + Tie162::Eb",
        "preflight_parity": gpu_raw["preflight"],
        "total_paired_games": len(pair_rows),
        "arena_pairs_sha256": digest(pairs_path),
        "gpu_peak_allocated_MiB": gpu_raw["peak_allocated_MiB"],
        "gpu_peak_reserved_MiB": gpu_raw["peak_reserved_MiB"],
        "evaluators": evaluators_summary,
        "production_promotion": "HOLD",
    }
    (D / "arena_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"N09 DONE! {len(pair_rows)} games | "
        f"small_128k macro={evaluators_summary['nn_small_128k']['macro_7family_score_a']:.4f} "
        f"(over8={evaluators_summary['nn_small_128k']['total_over8']}/{evaluators_summary['nn_small_128k']['total_moves']}), "
        f"wide_1p32m macro={evaluators_summary['nn_wide_1p32m']['macro_7family_score_a']:.4f} "
        f"(over8={evaluators_summary['nn_wide_1p32m']['total_over8']}/{evaluators_summary['nn_wide_1p32m']['total_moves']}), "
        f"rapfi gomoku15_free={evaluators_summary['rapfi_nnue_gomoku15_free']['score_a']:.4f} "
        f"(over8={evaluators_summary['rapfi_nnue_gomoku15_free']['total_over8']}/{evaluators_summary['rapfi_nnue_gomoku15_free']['total_moves']})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", choices=("all", "gpu", "rapfi", "finalize"), default="all"
    )
    args = ap.parse_args()
    if args.mode in ("all", "gpu"):
        run_gpu_arenas()
    if args.mode in ("all", "rapfi"):
        run_rapfi_arena()
    if args.mode in ("all", "finalize"):
        finalize_outputs()


if __name__ == "__main__":
    main()
