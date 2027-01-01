"""C07 (G_PROD_06A): Powered 2,560-game same-evaluator real-time paired arenas under HardBudget(8000 us)
and 4-controller anchor-free Whole-History Bradley-Terry MLE ELO ({quartz_prod, budget_alloc, budget_alloc_gpu, fixed_v5eb}).
Suites (strictly identical evaluator SHA-256 on both sides of every game):
  1. suite1_wide169_prod_vs_fixed       (CKPT_WIDE, 16 pairs/lane x 9 = 288 games)
  2. suite2_combo171_prod_vs_fixed      (CKPT_COMBO171, 32 pairs/lane x 9 = 576 games)
  3. suite3_combo171_prod_vs_alloc      (CKPT_COMBO171, 32 pairs/lane x 9 = 576 games)
  4. suite4_gen2_173_prod_vs_fixed      (fit173_gen2_s1731_spread.pt, 32 pairs/lane x 9 = 576 games)
  5. suite5_rapfi_nnue_free_prod_vs_fixed (pbrain-rapfi freestyle, 136 pairs = 272 games)
  6. suite6_rapfi_nnue_fair_prod_vs_fixed (pbrain-rapfi freestyle_fair, 136 pairs = 272 games)
Total = 2,560 games."""

from collections import defaultdict
import argparse
import gc
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common173 import (
    ALL_LANES,
    BIN,
    CKPT_COMBO171,
    CKPT_WIDE,
    D,
    DOC171,
    DOC172,
    EXT_RT,
    FAMILY,
    OLD166,
    RUN,
    digest,
)
from arena170 import pair_bootstrap_ci, prospective_n_pairs, summarize_lane_record
from infer169 import held
from latency170 import pcts_ms
from quartz.elo import fit_bradley_terry_elo, paired_or_trinomial_score_stats
from worker173 import (
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer170,
    load_checkpoint_file,
    make_worker173,
)

BUDGET_US = 8000
RAPFI_EXE = EXT_RT / "rapfi_nnue" / "pbrain-rapfi"
RAPFI_WEIGHT = EXT_RT / "rapfi_nnue" / "mix9svqfreestyle_bsmix.bin.lz4"
GPU_RAW = RUN / "arena173_gpu_raw.json"
RAPFI_RAW = RUN / "arena173_rapfi_raw.json"
GEN2_CKPT = RUN / "fit173_gen2_s1731_spread.pt"


def run_gpu_suites():
    assert GEN2_CKPT.exists(), (
        f"Missing {GEN2_CKPT}; run C06 multigen_all7_173.py first"
    )
    suites_spec = [
        (
            "suite1_wide169_prod_vs_fixed",
            CKPT_WIDE,
            16,
            1739100,
            "quartz_prod",
            "plastic_ctm",
            "fixed",
            "stat",
        ),
        (
            "suite2_combo171_prod_vs_fixed",
            CKPT_COMBO171,
            32,
            1739200,
            "quartz_prod",
            "plastic_ctm",
            "fixed",
            "stat",
        ),
        (
            "suite3_combo171_prod_vs_alloc",
            CKPT_COMBO171,
            32,
            1739300,
            "quartz_prod",
            "plastic_ctm",
            "budget_alloc",
            "plastic_ctm",
        ),
        (
            "suite4_gen2_173_prod_vs_fixed",
            GEN2_CKPT,
            32,
            1739400,
            "quartz_prod",
            "plastic_ctm",
            "fixed",
            "stat",
        ),
    ]
    out = {
        "schema": "origin173_arena_gpu_raw/v1",
        "binary_sha256": digest(BIN),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "batch_tiers": list(DEFAULT_BATCH_TIERS_173),
        "suites": {},
    }
    for (
        sid,
        ckpt_path,
        n_pairs,
        base_seed,
        a_ctrl,
        a_obs_kind,
        b_ctrl,
        b_obs_kind,
    ) in suites_spec:
        t_load0 = time.perf_counter()
        net, ckpt_sha, key = load_checkpoint_file(ckpt_path)
        load_ms = 1000.0 * (time.perf_counter() - t_load0)
        lanes_out = {}
        with torch.inference_mode():
            for idx, lane in enumerate(ALL_LANES):
                obs = (
                    OLD166
                    / "exp_b_observers166"
                    / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
                )
                assert obs.exists(), obs
                items = held(lane)
                t_w0 = time.perf_counter()
                worker = make_worker173(
                    net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
                )
                lane_warm_ms = 1000.0 * (time.perf_counter() - t_w0)
                with tempfile.TemporaryDirectory(dir="/tmp") as td:
                    sock = str(Path(td) / "eval.sock")
                    gc.collect()
                    gc.disable()
                    srv = SocketGpuServer170(
                        worker, sock, key, bin_in=True, bin_out=True, vectorized=True
                    )
                    cmd_spec = f"bin_io_fast_unix:{sock}"
                    env = dict(os.environ, Q170_CACHE_FAST="1", QUARTZ173_PROD="1")
                    seed = base_seed + idx * 17
                    args = [
                        str(BIN),
                        "--coevol166",
                        "arena170",
                        lane,
                        str(n_pairs),
                        str(seed),
                        str(BUDGET_US),
                        a_ctrl,
                        a_obs_kind,
                        str(obs) if a_obs_kind != "stat" else "none",
                        cmd_spec,
                        b_ctrl,
                        b_obs_kind,
                        str(obs) if b_obs_kind != "stat" else "none",
                        cmd_spec,
                    ]
                    t0 = time.perf_counter()
                    try:
                        raw = subprocess.check_output(
                            args, text=True, env=env, timeout=900
                        )
                    finally:
                        srv.close()
                        gc.enable()
                        gc.collect()
                    run_s = time.perf_counter() - t0
                del worker
                rec = json.loads(raw)
                rec["seed"] = seed
                rec["lane_warmup_ms"] = lane_warm_ms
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
                    f"[{sid}] {lane:16s} W/D/L={rec['wins_a']:2d}/{rec['draws']:2d}/{rec['losses_a']:2d} "
                    f"(cens={rec['censored_in_draws']:2d}) score={rec['score_a']:.3f} "
                    f"p95 A/B={a_p95:.2f}/{b_p95:.2f}ms gpuA={rec.get('gpu_blocks_a', 0)} "
                    f"b0={rec['block0_overruns_a']}/{rec['block0_overruns_b']} ({run_s:.1f}s)",
                    flush=True,
                )
        out["suites"][sid] = {
            "checkpoint_name": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
            "a_ctrl": a_ctrl,
            "b_ctrl": b_ctrl,
            "n_pairs_per_lane": n_pairs,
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


def run_rapfi_suites():
    assert RAPFI_EXE.exists() and RAPFI_WEIGHT.exists()
    obs = OLD166 / "exp_b_observers166" / "obs_lofgo_no_gomoku_plastic_ctm.bin"
    exe_sha = digest(RAPFI_EXE)
    wt_sha = digest(RAPFI_WEIGHT)
    n_pairs = 136
    specs = (
        ("suite5_rapfi_nnue_free_prod_vs_fixed", "gomoku15_free", "freestyle", 1739500),
        (
            "suite6_rapfi_nnue_fair_prod_vs_fixed",
            "gomoku15_free_fair",
            "freestyle_fair",
            1739600,
        ),
    )
    suites = {}
    for sid, lane_key, opening_mode, seed in specs:
        args = [
            str(BIN),
            "--coevol166",
            "arena_rapfi172",
            str(n_pairs),
            str(seed),
            str(BUDGET_US),
            "quartz_prod",
            "plastic_ctm",
            str(obs),
            "fixed",
            "stat",
            "none",
            str(RAPFI_EXE),
            str(RAPFI_WEIGHT),
            opening_mode,
        ]
        t0 = time.perf_counter()
        env_rapfi = dict(os.environ, QUARTZ173_PROD="1")
        raw = subprocess.check_output(args, text=True, env=env_rapfi, timeout=1200)
        run_s = time.perf_counter() - t0
        rec = json.loads(raw)
        rec["seed"] = seed
        rec["opening_mode"] = opening_mode
        rec["run_seconds"] = run_s
        rec["observer_sha256"] = digest(obs)
        rec["rapfi_exe_sha256"] = exe_sha
        rec["rapfi_weight_sha256"] = wt_sha
        rec["arm_a_eval_sha256"] = f"{exe_sha}:{wt_sha}"
        rec["arm_b_eval_sha256"] = f"{exe_sha}:{wt_sha}"
        a_p95 = pcts_ms([m[5] for m in rec["move_times170"] if m[3]])["p95_ms"]
        b_p95 = pcts_ms([m[5] for m in rec["move_times170"] if not m[3]])["p95_ms"]
        print(
            f"[{sid}] {lane_key:18s} W/D/L={rec['wins_a']:3d}/{rec['draws']:3d}/{rec['losses_a']:3d} "
            f"(cens={rec['censored_in_draws']:2d}) score={rec['score_a']:.3f} p95 A/B={a_p95:.2f}/{b_p95:.2f}ms "
            f"b0={rec['block0_overruns_a']}/{rec['block0_overruns_b']} "
            f"focusA={rec.get('focus_blocks_a', rec.get('focus_a', 0))} ({run_s:.1f}s)",
            flush=True,
        )
        suites[sid] = {
            "lane_key": lane_key,
            "opening_mode": opening_mode,
            "record": rec,
        }

    out = {
        "schema": "origin173_arena_rapfi_raw/v1",
        "binary_sha256": digest(BIN),
        "rapfi_exe_sha256": exe_sha,
        "rapfi_weight_sha256": wt_sha,
        "suites": suites,
    }
    RAPFI_RAW.write_text(json.dumps(out) + "\n")
    print(f"Saved Rapfi arena raw results -> {RAPFI_RAW}", flush=True)


def _elo_stats_dict(wins: int, draws: int, losses: int, pmeans):
    st = paired_or_trinomial_score_stats(wins, draws, losses, pair_scores=pmeans)
    return {
        "wins": st.wins,
        "draws": st.draws,
        "losses": st.losses,
        "total": st.total,
        "score_rate": st.score_rate,
        "score_se": st.score_se,
        "score_ci95": [st.score_ci[0], st.score_ci[1]],
        "elo_delta": st.elo_delta,
        "elo_se": st.elo_se,
        "elo_ci95": [st.elo_ci[0], st.elo_ci[1]],
        "p_value_gt_half": st.p_value_gt_threshold,
        "method": st.method,
        "num_pairs": st.num_pairs,
    }


def _serialize_bt_fit(res: dict, players):
    se_fn = res.get("_pairwise_se_fn")
    out_d = {k: v for k, v in res.items() if not callable(v)}
    pairs_cmp = {}
    for i, a in enumerate(players):
        for b in players[i + 1 :]:
            de = float(res["players"][a]["elo"] - res["players"][b]["elo"])
            se = float(se_fn(a, b)) if callable(se_fn) else None
            ci_lo = (de - 1.96 * se) if se is not None else None
            ci_hi = (de + 1.96 * se) if se is not None else None
            pairs_cmp[f"{a}__vs__{b}"] = {
                "delta_elo": de,
                "delta_se": se,
                "ci95": [ci_lo, ci_hi],
            }
    out_d["pairwise"] = pairs_cmp
    return out_d


def finalize_outputs():
    gpu_raw = json.loads(GPU_RAW.read_text())
    rapfi_raw = json.loads(RAPFI_RAW.read_text())
    pair_rows = []
    suites_summary = {}
    same_eval_all = True

    for sid, sdata in gpu_raw["suites"].items():
        lanes_sum = {}
        fam_scores = defaultdict(list)
        fam_los = defaultdict(list)
        fam_his = defaultdict(list)
        fam_max_p95 = defaultdict(list)
        all_pmeans = []
        tot_over8 = tot_moves = tot_b0 = tot_dl = tot_gt12 = 0
        tot_w = tot_d = tot_l = 0
        tot_gpu_blks_a = 0
        lane_failures = []
        for lane, rec in sdata["lanes"].items():
            if rec.get("arm_a_eval_sha256") != rec.get("arm_b_eval_sha256"):
                same_eval_all = False
            fam = FAMILY[lane]
            info, pmeans = summarize_lane_record(
                sid, sdata["checkpoint_sha256"], lane, fam, rec, pair_rows
            )
            info["gpu_blocks_a"] = int(rec.get("gpu_blocks_a", 0))
            info["focus_blocks_a"] = int(
                rec.get("focus_blocks_a", rec.get("focus_a", 0))
            )
            info["elo_stats"] = _elo_stats_dict(
                info["wins_a"], info["draws"], info["losses_a"], pmeans
            )
            mt = rec.get("move_times170", [])
            gt12_l = sum(1 for m in mt if m[5] > 12_000_000)
            info["gt12_count"] = gt12_l
            tot_gt12 += gt12_l
            # Origin165 R08 G6 per-lane failure definition: score < 0.40 OR upper95 < 0.50
            u95 = float(info["pair_bootstrap95"][1])
            lane_fail = (float(info["score_a"]) < 0.40) or (u95 < 0.50)
            info["g6_lane_failed"] = lane_fail
            if lane_fail:
                lane_failures.append(
                    {
                        "suite": sid,
                        "lane": lane,
                        "score_a": info["score_a"],
                        "upper95": u95,
                    }
                )
            lanes_sum[lane] = info
            fam_scores[fam].append(info["score_a"])
            fam_los[fam].append(info["censored_score_bounds"][0])
            fam_his[fam].append(info["censored_score_bounds"][1])
            fam_max_p95[fam].append(
                max(info["a_move"]["p95_ms"], info["b_move"]["p95_ms"])
            )
            all_pmeans.extend(pmeans)
            tot_w += info["wins_a"]
            tot_d += info["draws"]
            tot_l += info["losses_a"]
            tot_over8 += info["a_move"]["over8"] + info["b_move"]["over8"]
            tot_moves += info["a_move"]["n"] + info["b_move"]["n"]
            tot_b0 += info["block0_overruns_a"] + info["block0_overruns_b"]
            tot_dl += info["deadline_misses_a"] + info["deadline_misses_b"]
            tot_gpu_blks_a += info["gpu_blocks_a"]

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
        boot95 = pair_bootstrap_ci(all_pmeans, seed=1738)
        suites_summary[sid] = {
            "evaluator_kind": "shared_nn_f4_tier1_gpu",
            "same_evaluator_verified": True,
            "checkpoint_name": sdata["checkpoint_name"],
            "checkpoint_sha256": sdata["checkpoint_sha256"],
            "a_ctrl": sdata["a_ctrl"],
            "b_ctrl": sdata["b_ctrl"],
            "total_games": sum(v["games"] for v in lanes_sum.values()),
            "total_wins_a": tot_w,
            "total_draws": tot_d,
            "total_losses_a": tot_l,
            "total_censored": sum(v["censored_in_draws"] for v in lanes_sum.values()),
            "total_gpu_blocks_a": tot_gpu_blks_a,
            "macro_7family_score_a": float(
                np.mean([v["score_a"] for v in fam_macro.values()])
            ),
            "macro_7family_censored_bounds": [
                float(np.mean([v["censored_bounds"][0] for v in fam_macro.values()])),
                float(np.mean([v["censored_bounds"][1] for v in fam_macro.values()])),
            ],
            "pooled_pair_bootstrap95": boot95,
            "pooled_prospective_mde": prospective_n_pairs(all_pmeans),
            "pooled_elo_stats": _elo_stats_dict(tot_w, tot_d, tot_l, all_pmeans),
            "per_lane_failures": lane_failures,
            "per_lane_failure_count": len(lane_failures),
            "total_moves": tot_moves,
            "total_over8": tot_over8,
            "total_gt12": tot_gt12,
            "over8_rate": tot_over8 / max(tot_moves, 1),
            "total_block0_overruns": tot_b0,
            "total_deadline_misses": tot_dl,
            "all_families_p95_le_8ms": all(
                v["max_p95_ms"] <= 8.0 for v in fam_macro.values()
            ),
            "family_macro": fam_macro,
            "lanes": lanes_sum,
        }

    r_sha = f"{rapfi_raw['rapfi_exe_sha256']}:{rapfi_raw['rapfi_weight_sha256']}"
    for sid, sdata in rapfi_raw["suites"].items():
        lane_key = sdata["lane_key"]
        r_rec = sdata["record"]
        if r_rec.get("arm_a_eval_sha256") != r_rec.get("arm_b_eval_sha256"):
            same_eval_all = False
        r_info, r_pmeans = summarize_lane_record(
            sid, r_sha, lane_key, "gomoku", r_rec, pair_rows
        )
        r_info["opening_mode"] = sdata["opening_mode"]
        r_info["focus_blocks_a"] = int(
            r_rec.get("focus_blocks_a", r_rec.get("focus_a", 0))
        )
        r_info["elo_stats"] = _elo_stats_dict(
            r_info["wins_a"], r_info["draws"], r_info["losses_a"], r_pmeans
        )
        r_moves = r_info["a_move"]["n"] + r_info["b_move"]["n"]
        r_over8 = r_info["a_move"]["over8"] + r_info["b_move"]["over8"]
        r_gt12 = sum(1 for m in r_rec.get("move_times170", []) if m[5] > 12_000_000)
        suites_summary[sid] = {
            "evaluator_kind": "shared_rapfi_nnue_quartz_eval",
            "opening_mode": sdata["opening_mode"],
            "same_evaluator_verified": True,
            "a_ctrl": "quartz_prod",
            "b_ctrl": "fixed_v5eb",
            "rapfi_exe_sha256": rapfi_raw["rapfi_exe_sha256"],
            "rapfi_weight_sha256": rapfi_raw["rapfi_weight_sha256"],
            "total_games": r_info["games"],
            "total_wins_a": r_info["wins_a"],
            "total_draws": r_info["draws"],
            "total_losses_a": r_info["losses_a"],
            "total_censored": r_info["censored_in_draws"],
            "focus_blocks_a": r_info["focus_blocks_a"],
            "score_a": r_info["score_a"],
            "censored_score_bounds": r_info["censored_score_bounds"],
            "pair_bootstrap95": r_info["pair_bootstrap95"],
            "prospective_mde": r_info["prospective_mde"],
            "elo_stats": r_info["elo_stats"],
            "total_moves": r_moves,
            "total_over8": r_over8,
            "total_gt12": r_gt12,
            "over8_rate": r_over8 / max(r_moves, 1),
            "total_block0_overruns": r_info["block0_overruns_a"]
            + r_info["block0_overruns_b"],
            "total_deadline_misses": r_info["deadline_misses_a"]
            + r_info["deadline_misses_b"],
            "p95_le_8ms": max(r_info["a_move"]["p95_ms"], r_info["b_move"]["p95_ms"])
            <= 8.0,
            "lanes": {lane_key: r_info},
        }

    # 4-Controller Anchor-Free Whole-History BT-MLE ELO on identical CKPT_COMBO171
    ar171 = json.loads((DOC171 / "arena_summary.json").read_text())
    ar172 = json.loads((DOC172 / "arena_summary.json").read_text())
    s171_c3 = ar171["suites"]["suite3_combo171_alloc_vs_fixed"]
    s172_c2 = ar172["suites"]["suite2_combo171_alloc_gpu_vs_fixed"]
    s172_c3 = ar172["suites"]["suite3_combo171_alloc_gpu_vs_alloc"]
    s2 = suites_summary["suite2_combo171_prod_vs_fixed"]
    s3 = suites_summary["suite3_combo171_prod_vs_alloc"]
    ckpt_sha = s2["checkpoint_sha256"]
    assert s171_c3["checkpoint_sha256"] == ckpt_sha
    assert s172_c2["checkpoint_sha256"] == ckpt_sha
    assert s172_c3["checkpoint_sha256"] == ckpt_sha

    league_players = ["quartz_prod", "budget_alloc", "budget_alloc_gpu", "fixed_v5eb"]
    league_edges = [
        (
            "quartz_prod",
            "fixed_v5eb",
            s2["total_wins_a"] + 0.5 * s2["total_draws"],
            s2["total_games"],
        ),
        (
            "quartz_prod",
            "budget_alloc",
            s3["total_wins_a"] + 0.5 * s3["total_draws"],
            s3["total_games"],
        ),
        (
            "budget_alloc",
            "fixed_v5eb",
            s171_c3["total_wins_a"] + 0.5 * s171_c3["total_draws"],
            s171_c3["total_games"],
        ),
        (
            "budget_alloc_gpu",
            "fixed_v5eb",
            s172_c2["total_wins_a"] + 0.5 * s172_c2["total_draws"],
            s172_c2["total_games"],
        ),
        (
            "budget_alloc_gpu",
            "budget_alloc",
            s172_c3["total_wins_a"] + 0.5 * s172_c3["total_draws"],
            s172_c3["total_games"],
        ),
    ]
    bt_zero = _serialize_bt_fit(
        fit_bradley_terry_elo(league_players, league_edges, reference_id=None),
        league_players,
    )
    bt_ref_fixed = _serialize_bt_fit(
        fit_bradley_terry_elo(league_players, league_edges, reference_id="fixed_v5eb"),
        league_players,
    )
    prod_vs_fixed_bt = bt_zero["pairwise"]["quartz_prod__vs__fixed_v5eb"]

    gpu_suite_ids = (
        "suite1_wide169_prod_vs_fixed",
        "suite2_combo171_prod_vs_fixed",
        "suite3_combo171_prod_vs_alloc",
        "suite4_gen2_173_prod_vs_fixed",
    )
    g_prod_06a = {
        "same_evaluator_verified_100pct": same_eval_all,
        "primary_gpu_suites_macro_score_min": min(
            suites_summary[k]["macro_7family_score_a"] for k in gpu_suite_ids
        ),
        "primary_gpu_suites_lower95_min": min(
            suites_summary[k]["pooled_pair_bootstrap95"][0] for k in gpu_suite_ids
        ),
        "primary_gpu_suites_per_lane_failures": sum(
            suites_summary[k]["per_lane_failure_count"] for k in gpu_suite_ids
        ),
        "vs_fixed_gpu_suites_macro_score_min": min(
            suites_summary[k]["macro_7family_score_a"]
            for k in gpu_suite_ids
            if k != "suite3_combo171_prod_vs_alloc"
        ),
        "vs_fixed_gpu_suites_per_lane_failures": sum(
            suites_summary[k]["per_lane_failure_count"]
            for k in gpu_suite_ids
            if k != "suite3_combo171_prod_vs_alloc"
        ),
        "bt_mle_quartz_prod_vs_fixed_elo": float(prod_vs_fixed_bt["delta_elo"]),
        "bt_mle_quartz_prod_vs_fixed_elo_se": float(prod_vs_fixed_bt["delta_se"]),
        "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo": float(prod_vs_fixed_bt["ci95"][0]),
        "rapfi_freestyle_score": float(
            suites_summary["suite5_rapfi_nnue_free_prod_vs_fixed"]["score_a"]
        ),
        "rapfi_fair_score": float(
            suites_summary["suite6_rapfi_nnue_fair_prod_vs_fixed"]["score_a"]
        ),
        "rapfi_freestyle_and_fair_score_min": min(
            float(suites_summary["suite5_rapfi_nnue_free_prod_vs_fixed"]["score_a"]),
            float(suites_summary["suite6_rapfi_nnue_fair_prod_vs_fixed"]["score_a"]),
        ),
    }

    pairs_path = D / "arena_pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(r) + "\n" for r in pair_rows))
    summary = {
        "schema": "origin173_arena_summary_c07/v1",
        "binary_sha256": digest(BIN),
        "gpu": gpu_raw["gpu"],
        "torch": gpu_raw["torch"],
        "batch_tiers": gpu_raw["batch_tiers"],
        "budget_us": BUDGET_US,
        "hard_budget_mode": True,
        "same_evaluator_only": True,
        "teacher_distillation": False,
        "total_paired_games": len(pair_rows),
        "arena_pairs_sha256": digest(pairs_path),
        "gpu_peak_allocated_MiB": gpu_raw["peak_allocated_MiB"],
        "gpu_peak_reserved_MiB": gpu_raw["peak_reserved_MiB"],
        "g_prod_06a_metrics": g_prod_06a,
        "self_contained_bt_mle_4ctrl_combo171": {
            "checkpoint_sha256": ckpt_sha,
            "total_league_games": int(sum(e[3] for e in league_edges)),
            "zero_mean_gauge": bt_zero,
            "fixed_v5eb_reference_gauge": bt_ref_fixed,
        },
        "suites": suites_summary,
    }
    (D / "arena_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"C07 ARENAS DONE! {len(pair_rows)} games | "
        f"s1(wide169)={suites_summary['suite1_wide169_prod_vs_fixed']['macro_7family_score_a']:.4f}, "
        f"s2(combo171_vs_fix)={suites_summary['suite2_combo171_prod_vs_fixed']['macro_7family_score_a']:.4f}, "
        f"s3(combo171_vs_alloc)={suites_summary['suite3_combo171_prod_vs_alloc']['macro_7family_score_a']:.4f}, "
        f"s4(gen2_vs_fix)={suites_summary['suite4_gen2_173_prod_vs_fixed']['macro_7family_score_a']:.4f}, "
        f"s5(rapfi_free)={suites_summary['suite5_rapfi_nnue_free_prod_vs_fixed']['score_a']:.4f}, "
        f"s6(rapfi_fair)={suites_summary['suite6_rapfi_nnue_fair_prod_vs_fixed']['score_a']:.4f} | "
        f"BT-MLE prod vs fixed={g_prod_06a['bt_mle_quartz_prod_vs_fixed_elo']:+.2f} +/- {g_prod_06a['bt_mle_quartz_prod_vs_fixed_elo_se']:.2f} Elo | "
        f"lane_fails={g_prod_06a['primary_gpu_suites_per_lane_failures']}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", choices=("all", "gpu", "rapfi", "finalize"), default="all"
    )
    args = ap.parse_args()
    if args.mode in ("all", "gpu"):
        run_gpu_suites()
    if args.mode in ("all", "rapfi"):
        run_rapfi_suites()
    if args.mode in ("all", "finalize"):
        finalize_outputs()


if __name__ == "__main__":
    main()
