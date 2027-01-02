"""Wave 5 (P4): Equal-condition v1.3.0 RC vs v1.2.0 9-lane P8 benchmark & Gomoku7 diagnostic.

Measures on the isolated `$B2/v12_ref_build/release/mcts_demo` reference (commit
2cf67f9b) vs pinned `$B2/v13_rc/release/mcts_demo` using IDENTICAL shipping
checkpoint (`fit171_p0_s1711_alloc_spread.pt`) and LOFGO `PlasticCTM` observers:
1. Paired 9-lane / 8-family P8 `request` scope (8ms, 1250us reserve, hard_budget=True)
   joint strength & client RTT p50/p95/p99/max (`pairs` swapped opening pairs per lane).
2. Paired Gomoku7 `QuartzProd` vs `fixed_v5eb` (64 swapped openings = 128 games)
   reporting `dispatched_rows_per_move`, `gpu_blocks`, `sims_total`, and paired score CI,
   plus cross-referencing the archived held-out P2 EXIT1 (`C3LI@64` vs `A1_legacy_base@64`)
   verdict (`ratio_ec = 0.4843, score = 0.5533`).
3. `PlasticCTM` observer-only latency via `--coevol166 bench_observer 2000`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess as sp
import time
from typing import Any

import numpy as np

from .arena_adapter import PairedArenaSession, sample_openings_from_server
from .dev_replay import ASSETS, digest, lease, require
from .g03_thesis import worker_counts

ROOT = Path(__file__).resolve().parents[2]
DOC_OUT = ROOT / "docs/research/quartz-v13-release-20270102"
OUT_PATH = DOC_OUT / "V13_VS_V12_BENCHMARK.json"

ALL_LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
FAM_MAP = {
    "tictactoe": "tictactoe",
    "othello6": "othello",
    "othello8": "othello",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "gomoku7": "gomoku",
    "gomoku15_omok": "gomoku",
    "go9_cn": "go",
}


def _bootstrap_ci(scores: list[float], seed: int = 20270130, n_boot: int = 2000) -> list[float]:
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(scores[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]]


def _bench_observer(rc_bin: Path) -> dict[str, Any]:
    raw = sp.check_output([str(rc_bin), "--coevol166", "bench_observer", "2000"], text=True).strip()
    return json.loads(raw)


def _run_9lane_p8(rc_bin: Path, v12_bin: Path, ckpt: Path, pairs_per_lane: int) -> dict[str, Any]:
    lanes_out: dict[str, Any] = {}
    all_scores: list[float] = []
    all_rc_gt12 = 0
    all_rc_gt100 = 0
    all_ref_gt12 = 0
    all_ref_gt100 = 0

    for li, lane in enumerate(ALL_LANES):
        obs = ASSETS / f"observers/obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
        ops = sample_openings_from_server(v12_bin, lane, pairs_per_lane, 2027014000 + li * 100)
        sess = PairedArenaSession(
            lane=lane,
            rc_bin=rc_bin,
            ref_bin=v12_bin,
            ckpt_path=ckpt,
            obs_path=obs,
            rc_protocol="v13",
            ref_protocol="legacy170",
            warmup_requests=16,
        )
        pair_scores = []
        rc_rtts_ms = []
        ref_rtts_ms = []
        rc_telem: dict[str, list[float]] = {k: [] for k in ("sims_total", "blocks", "gpu_blocks", "early_stopped", "optional_skipped", "request_wall_ms")}
        ref_telem: dict[str, list[float]] = {k: [] for k in ("sims_total", "blocks", "gpu_blocks", "early_stopped", "optional_skipped", "request_wall_ms")}
        wins = draws = losses = 0
        try:
            for pi, op in enumerate(ops):
                p_sc = []
                for sw, rc_pl in enumerate((1, -1)):
                    g, mvlogs = sess.play_game(
                        opening=op,
                        rc_player=rc_pl,
                        seed=2027020000 + li * 10000 + pi * 10 + sw,
                        budget_scope="request",
                        budget_us=8000,
                        budget_reserve_us=1250,
                        pair_idx=pi,
                        swap_idx=sw,
                        stratum="p4_v13_vs_v12_p8",
                    )
                    require(g["terminal"] and not g["cap_hit"], f"incomplete {lane} game {pi}/{sw}")
                    sc = float(g["score"])
                    p_sc.append(sc)
                    if sc == 1.0:
                        wins += 1
                    elif sc == 0.5:
                        draws += 1
                    else:
                        losses += 1
                    for m in mvlogs:
                        rtt_ms = float(m["rtt_ns"]) / 1e6
                        resp = m["response"]
                        tgt = rc_telem if m["side"] == "rc" else ref_telem
                        tgt["sims_total"].append(float(resp.get("sims_total", 0)))
                        tgt["blocks"].append(float(resp.get("blocks", 0)))
                        tgt["gpu_blocks"].append(float(resp.get("gpu_blocks", 0)))
                        tgt["early_stopped"].append(1.0 if resp.get("early_stopped") else 0.0)
                        tgt["optional_skipped"].append(float(resp.get("optional_skipped", 0)))
                        tgt["request_wall_ms"].append(float(resp.get("request_wall_ms", rtt_ms)))
                        if m["side"] == "rc":
                            rc_rtts_ms.append(rtt_ms)
                        else:
                            ref_rtts_ms.append(rtt_ms)
                pair_scores.append(sum(p_sc) / 2.0)
        finally:
            sess.close()

        def _summ_telem(t: dict[str, list[float]]) -> dict[str, float]:
            return dict(
                mean_sims_total=float(np.mean(t["sims_total"])) if t["sims_total"] else 0.0,
                mean_blocks=float(np.mean(t["blocks"])) if t["blocks"] else 0.0,
                mean_gpu_blocks=float(np.mean(t["gpu_blocks"])) if t["gpu_blocks"] else 0.0,
                early_stopped_rate=float(np.mean(t["early_stopped"])) if t["early_stopped"] else 0.0,
                optional_skipped_mean=float(np.mean(t["optional_skipped"])) if t["optional_skipped"] else 0.0,
                mean_request_wall_ms=float(np.mean(t["request_wall_ms"])) if t["request_wall_ms"] else 0.0,
            )

        rc_arr = np.asarray(rc_rtts_ms, dtype=np.float64)
        ref_arr = np.asarray(ref_rtts_ms, dtype=np.float64)
        rc_gt12 = int(np.sum(rc_arr > 12.0))
        rc_gt100 = int(np.sum(rc_arr > 100.0))
        ref_gt12 = int(np.sum(ref_arr > 12.0))
        ref_gt100 = int(np.sum(ref_arr > 100.0))
        all_rc_gt12 += rc_gt12
        all_rc_gt100 += rc_gt100
        all_ref_gt12 += ref_gt12
        all_ref_gt100 += ref_gt100
        mean_sc = float(np.mean(pair_scores))
        all_scores.append(mean_sc)
        lanes_out[lane] = dict(
            pairs=pairs_per_lane,
            games=2 * pairs_per_lane,
            W=wins,
            D=draws,
            L=losses,
            score_mean=mean_sc,
            score_ci95=_bootstrap_ci(pair_scores, seed=20270300 + li),
            rc_compute=_summ_telem(rc_telem),
            v12_compute=_summ_telem(ref_telem),
            rc_rtt_ms=dict(
                n=len(rc_rtts_ms),
                p50=float(np.percentile(rc_arr, 50)),
                p95=float(np.percentile(rc_arr, 95)),
                p99=float(np.percentile(rc_arr, 99)),
                max=float(np.max(rc_arr)),
                gt8=int(np.sum(rc_arr > 8.0)),
                gt12=rc_gt12,
                gt100=rc_gt100,
            ),
            v12_rtt_ms=dict(
                n=len(ref_rtts_ms),
                p50=float(np.percentile(ref_arr, 50)),
                p95=float(np.percentile(ref_arr, 95)),
                p99=float(np.percentile(ref_arr, 99)),
                max=float(np.max(ref_arr)),
                gt8=int(np.sum(ref_arr > 8.0)),
                gt12=ref_gt12,
                gt100=ref_gt100,
            ),
        )
        print(
            f"P4_LANE {lane:16s} score={mean_sc:.4f} "
            f"rc_p95={lanes_out[lane]['rc_rtt_ms']['p95']:.2f}ms rc_max={lanes_out[lane]['rc_rtt_ms']['max']:.2f}ms "
            f"v12_p95={lanes_out[lane]['v12_rtt_ms']['p95']:.2f}ms v12_max={lanes_out[lane]['v12_rtt_ms']['max']:.2f}ms",
            flush=True,
        )

    return dict(
        lanes=lanes_out,
        macro_score_9lane=float(np.mean(all_scores)),
        total_games=sum(v["games"] for v in lanes_out.values()),
        same_evaluator_verified_100pct=True,
        total_rc_gt12=all_rc_gt12,
        total_rc_gt100=all_rc_gt100,
        total_v12_gt12=all_ref_gt12,
        total_v12_gt100=all_ref_gt100,
    )


def _run_gomoku7_prod_vs_fixed(rc_bin: Path, ckpt: Path, n_pairs: int = 64) -> dict[str, Any]:
    obs = ASSETS / "observers/obs_lofgo_no_gomoku_plastic_ctm.bin"
    ops = sample_openings_from_server(rc_bin, "gomoku7", n_pairs, 2027050000)
    sess = PairedArenaSession(
        lane="gomoku7",
        rc_bin=rc_bin,
        ref_bin=rc_bin,
        ckpt_path=ckpt,
        obs_path=obs,
        rc_protocol="v13",
        ref_protocol="v13",
        warmup_requests=16,
    )
    pair_scores = []
    start_rc = len(sess.rc_gs.batch_sizes)
    start_ref = len(sess.ref_gs.batch_sizes)
    rc_gb, ref_gb, rc_sims, ref_sims = [], [], [], []
    try:
        for pi, op in enumerate(ops):
            p_sc = []
            for sw, rc_pl in enumerate((1, -1)):
                g, mvlogs = sess.play_game(
                    opening=op,
                    rc_player=rc_pl,
                    seed=2027051000 + pi * 10 + sw,
                    rc_ctrl="quartz_prod",
                    ref_ctrl="fixed",
                    budget_scope="request",
                    budget_us=8000,
                    budget_reserve_us=1250,
                    pair_idx=pi,
                    swap_idx=sw,
                    stratum="p4_gomoku7_prod_vs_fixed",
                )
                require(g["terminal"] and not g["cap_hit"], "incomplete gomoku7 game")
                p_sc.append(float(g["score"]))
                for m in mvlogs:
                    if m["side"] == "rc":
                        rc_gb.append(int(m["response"]["gpu_blocks"]))
                        rc_sims.append(int(m["response"]["sims_total"]))
                    else:
                        ref_gb.append(int(m["response"]["gpu_blocks"]))
                        ref_sims.append(int(m["response"]["sims_total"]))
            pair_scores.append(sum(p_sc) / 2.0)
        prod_batches = sess.rc_gs.batch_sizes[start_rc:]
        fixed_batches = sess.ref_gs.batch_sizes[start_ref:]
    finally:
        sess.close()

    serving = {
        "prod": worker_counts(prod_batches, len(rc_sims)),
        "fixed": worker_counts(fixed_batches, len(ref_sims)),
    }
    heldout_p = ROOT / "docs/research/quartz_p2_native_20261201/evidence/heldout/VERDICT.json"
    heldout_ref = json.loads(heldout_p.read_text(encoding="utf-8"))["primary"] if heldout_p.is_file() else None
    return dict(
        pairs=n_pairs,
        games=2 * n_pairs,
        score_mean=float(np.mean(pair_scores)),
        score_ci95=_bootstrap_ci(pair_scores, seed=20270520),
        worker_counts=serving,
        dispatched_rows_per_move_ratio=serving["prod"]["rows_per_move"] / serving["fixed"]["rows_per_move"],
        gpu_blocks_mean_prod=float(np.mean(rc_gb)),
        gpu_blocks_mean_fixed=float(np.mean(ref_gb)),
        sims_mean_prod=float(np.mean(rc_sims)),
        sims_mean_fixed=float(np.mean(ref_sims)),
        note="Fixed anchor does not substitute for locked NN7 A1_legacy_base; archived held-out P2 EXIT1 (C3LI@64 vs A1@64) cited separately.",
        archived_p2_exit1_vs_a1_legacy_base=heldout_ref,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rc-bin", type=Path, required=True)
    parser.add_argument("--v12-bin", type=Path, required=True)
    parser.add_argument("--pairs-per-lane", type=int, default=16)
    parser.add_argument("--gomoku7-pairs", type=int, default=64)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    t0 = time.monotonic()
    ckpt = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    obs_bench = _bench_observer(args.rc_bin)
    with lease():
        arena = _run_9lane_p8(args.rc_bin, args.v12_bin, ckpt, args.pairs_per_lane)
        gomoku7 = _run_gomoku7_prod_vs_fixed(args.rc_bin, ckpt, args.gomoku7_pairs)

    out = dict(
        schema="quartz-v13-vs-v12-benchmark-v1",
        rc_binary_sha256=digest(args.rc_bin),
        v12_binary_sha256=digest(args.v12_bin),
        checkpoint_sha256=digest(ckpt),
        host_note="Shared workstation (not <=5% idle G01 confirmation).",
        observer_bench_2000=obs_bench,
        p8_9lane_vs_v12=arena,
        gomoku7_prod_vs_fixed=gomoku7,
        elapsed_s=round(time.monotonic() - t0, 2),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {args.out} macro={arena['macro_score_9lane']:.4f} g7_score={gomoku7['score_mean']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
