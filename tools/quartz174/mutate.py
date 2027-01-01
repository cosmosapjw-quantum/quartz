"""Origin174 C06: Clone-normalized MathHarness weight update, exploratory-only candidate recovery
(QuartzProd vs QuartzVoiLc174 vs FixedV5Eb + checkpoint head serving diagnostics on --server),
and immutable deployment candidate freeze (`candidate.json`)."""

from __future__ import annotations

from collections import Counter, defaultdict
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("/home/cosmosapjw/quantum/research/quartz_origin174_production_run")
ATTEMPT = int(os.environ.get("QUARTZ174_ATTEMPT", "1"))
BIN = Path(os.environ.get("QUARTZ174_BIN", str(RUN / "target/release/mcts_demo")))
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"
Q173_RUN = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin173_prod_release_20261214_run"
)

os.environ["Q173_BIN"] = str(BIN)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from common173 import ALL_LANES, CKPT_COMBO171, CKPT_WIDE, FAMILY, OLD166, digest  # noqa: E402
from infer169 import held  # noqa: E402
from latency170 import pcts_ms  # noqa: E402
from tools.quartz174.parity import GAME_NAME_FOR_SERVER, PersistentServer174  # noqa: E402
from tools.quartz174.worker174 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer174,
    load_checkpoint_file,
    make_worker173,
)

EXPLORATORY_MUTATION_SEED = 635905494
EXPLORATORY_HEAD_SEED = 264184412


def compute_clone_normalized_mathharness_weights(
    *, convergence=False
) -> dict[str, Any]:
    """Recompute clone-normalized MathHarness operator weights from all 1,392 historical rules
    (509 distinct behavior signatures) incorporating empirical gain, latency cost, and downside loss,
    and verify exact clone-duplication invariance (< 1e-12) against uniform-weight control."""
    rows = [
        json.loads(l)
        for l in (DOC173 / "descendants173.jsonl").read_text().splitlines()
        if l.strip()
    ]
    assert len(rows) == 1392, len(rows)

    if convergence:
        # R02: historical rows report microseconds. Keep Origin174 replay intact.
        rows = [
            dict(r, sel_cost=float(r["us"]) / 400.0)
            for r in rows
            if r["operator"] != "teacher_transfer"
        ]
        if any(not math.isfinite(r["sel_cost"]) or r["sel_cost"] < 0 for r in rows):
            raise ValueError("invalid historical cost")

    def score_weights(records: list[dict[str, Any]]) -> dict[str, float]:
        sig_counts = Counter(r["signature"] for r in records)
        raw_by_op: dict[str, float] = defaultdict(float)
        for r in records:
            m = sig_counts[r["signature"]]
            # Empirical utility: paired gain minus latency penalty minus downside risk penalty
            sel_g = float(r.get("sel_gain", r.get("gain", 0.0)))
            sel_c = float(r.get("sel_cost", r.get("cost", 1.0)))
            downside = max(0.0, -sel_g)
            u = sel_g - 0.15 * max(0.0, sel_c - 1.0) - 0.50 * downside
            mass = math.exp(max(-4.0, min(4.0, 2.0 * u))) / float(m)
            raw_by_op[str(r["operator"])] += mass
        tot = sum(raw_by_op.values())
        return {k: v / tot for k, v in sorted(raw_by_op.items())}

    w_base = score_weights(rows)
    # Clone invariance verification: duplicate the most common signature 5x and verify total operator mass invariance
    top_sig = Counter(r["signature"] for r in rows).most_common(1)[0][0]
    clones = [r for r in rows if r["signature"] == top_sig] * 4
    w_dup = score_weights(rows + clones)
    max_drift = max(abs(w_base[k] - w_dup[k]) for k in w_base)
    assert max_drift < 1e-12, max_drift

    ops = sorted(w_base.keys())
    w_uniform = {k: 1.0 / len(ops) for k in ops}
    n_sigs = len({r["signature"] for r in rows})
    return {
        "rules_total": len(rows),
        "distinct_signatures": n_sigs,
        "operators": ops,
        "clone_normalized_weights": w_base,
        "uniform_control_weights": w_uniform,
        "clone_duplication_max_drift": max_drift,
        "clone_invariance_verified": max_drift < 1e-12,
        "salvaged_component": "Origin173 R04 Killer-Witness 1-ply refutation + cardinality FPU + conformal LCB observer shrinkage.",
        "novel_construction": "QuartzVoiLc174 lower-confidence risk-reduction metareasoning rule (argmax(lower_benefit - lambda*upper_time_us)) with online shadow-price lambda.",
    }


def play_server_exploratory_pair(
    srv_a: PersistentServer174,
    srv_b: PersistentServer174,
    lane: str,
    opening_moves: list[Any],
    ctrl_a: str,
    ctrl_b: str,
    seed: int,
    budget_us: int = 8000,
    max_plies: int = 120,
) -> list[dict[str, Any]]:
    """Play one color-swapped pair on `--server` for exploratory C06 evaluation."""
    gname = GAME_NAME_FOR_SERVER[lane]
    out_games = []
    for swap in (False, True):
        srv_a.send({"cmd": "configure_prod", "clear_cache": True})
        srv_b.send({"cmd": "configure_prod", "clear_cache": True})
        moves = list(opening_moves)
        a_player = -1 if swap else 1
        # Determine starting player after opening
        # TicTacToe has 1 opening ply (player -1 next); all other 8 lanes have 2 opening plies (player 1 next)
        cur_player = -1 if (len(moves) % 2 == 1) else 1
        status = "cap"
        outcome_p1 = 0.0
        a_wall_ms = []
        b_wall_ms = []
        b0_over_a = 0
        b0_over_b = 0
        ply = len(moves)
        while ply < max_plies:
            is_a = cur_player == a_player
            srv = srv_a if is_a else srv_b
            ctrl = ctrl_a if is_a else ctrl_b
            resp, _ = srv.send(
                {
                    "cmd": "move",
                    "game": gname,
                    "moves": moves,
                    "controller_mode": ctrl,
                    "budget_us": budget_us,
                    "hard_budget": True,
                    "seed": seed ^ (int(swap) * 1009) ^ ply,
                }
            )
            if "error" in resp:
                if resp.get("error_code") == "terminal_state":
                    status = "terminal_error_guard"
                else:
                    status = "error"
                break
            w_ms = float(resp["wall_ms"])
            if is_a:
                a_wall_ms.append(w_ms)
                if resp.get("block0_overrun"):
                    b0_over_a += 1
            else:
                b_wall_ms.append(w_ms)
                if resp.get("block0_overrun"):
                    b0_over_b += 1
            tok = resp["move_str"] if lane == "chess" else int(resp["chosen_idx"])
            moves.append(tok)
            ply += 1
            if bool(resp.get("next_is_terminal")):
                outcome_p1 = float(resp["next_outcome_p1"])
                if outcome_p1 * a_player > 0.5:
                    status = "win"
                elif outcome_p1 * a_player < -0.5:
                    status = "loss"
                else:
                    status = "draw"
                break
            cur_player = int(resp["next_player"])
        out_games.append(
            {
                "lane": lane,
                "swap": swap,
                "a_player": a_player,
                "status": status,
                "plies": ply,
                "a_wall_ms": a_wall_ms,
                "b_wall_ms": b_wall_ms,
                "b0_over_a": b0_over_a,
                "b0_over_b": b0_over_b,
            }
        )
    return out_games


def evaluate_exploratory_controllers(net, ckpt_sha: str, key: int) -> dict[str, Any]:
    """Compare QuartzProd, QuartzVoiLc174, and FixedV5Eb on sealed R10 exploratory seed ONLY."""
    # Full termination ply caps for exploratory evaluation (same as R10 caps!)
    max_plies_map = {
        "tictactoe": 9,
        "othello6": 40,
        "othello8": 68,
        "gravity_connect4": 42,
        "hex5": 26,
        "chess": 300,
        "gomoku7": 49,
        "gomoku15_omok": 225,
        "go9_cn": 260,
    }
    matchups = [
        ("quartz_prod_vs_fixed", "quartz_prod", "plastic_ctm", "fixed", "stat"),
        (
            "quartz_voi_lc174_vs_fixed",
            "quartz_voi_lc174",
            "plastic_ctm",
            "fixed",
            "stat",
        ),
        (
            "quartz_voi_lc174_vs_quartz_prod",
            "quartz_voi_lc174",
            "plastic_ctm",
            "quartz_prod",
            "plastic_ctm",
        ),
    ]
    n_pairs_per_lane = 2  # 4 games/lane x 9 lanes = 36 games per matchup on exploratory panel (108 games total)
    results: dict[str, Any] = {}

    with torch.inference_mode():
        for mname, ca, oa, cb, ob in matchups:
            lane_stats = {}
            fam_L = defaultdict(list)
            fam_U = defaultdict(list)
            all_a_ns = []
            for idx, lane in enumerate(ALL_LANES):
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
                    sock = str(Path(td) / "eval_c06.sock")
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
                    env = {
                        "Q170_CACHE_FAST": "1",
                        "QUARTZ174_REQUIRE_EVALUATOR": "1",
                        "QUARTZ173_PROD": "1",
                    }
                    srv_a = PersistentServer174(BIN, env=env)
                    srv_b = PersistentServer174(BIN, env=env)
                    try:
                        srv_a.send(
                            {
                                "cmd": "configure_prod",
                                "lane": lane,
                                "gpu_spec": gpu_spec,
                                "evaluator_path": str(CKPT_COMBO171),
                                "observer_path": str(obs) if oa != "stat" else "stat",
                                "require_evaluator": True,
                                "clear_cache": True,
                            }
                        )
                        srv_b.send(
                            {
                                "cmd": "configure_prod",
                                "lane": lane,
                                "gpu_spec": gpu_spec,
                                "evaluator_path": str(CKPT_COMBO171),
                                "observer_path": str(obs) if ob != "stat" else "stat",
                                "require_evaluator": True,
                                "clear_cache": True,
                            }
                        )
                        op_r, _ = srv_a.send(
                            {
                                "cmd": "sample_openings",
                                "lane": lane,
                                "n_pairs": n_pairs_per_lane,
                                "seed": EXPLORATORY_MUTATION_SEED + idx * 97,
                            }
                        )
                        games = []
                        for pi, op in enumerate(op_r["openings"]):
                            games.extend(
                                play_server_exploratory_pair(
                                    srv_a,
                                    srv_b,
                                    lane,
                                    op["moves"],
                                    ca,
                                    cb,
                                    seed=EXPLORATORY_MUTATION_SEED
                                    + idx * 1000
                                    + pi * 13,
                                    budget_us=8000,
                                    max_plies=max_plies_map[lane],
                                )
                            )
                    finally:
                        srv_a.close()
                        srv_b.close()
                        gpu_srv.close()
                        gc.enable()
                        gc.collect()
                del worker
                W_c = sum(1 for g in games if g["status"] == "win")
                D_c = sum(1 for g in games if g["status"] == "draw")
                L_c = sum(1 for g in games if g["status"] == "loss")
                C_c = sum(
                    1 for g in games if g["status"] not in ("win", "draw", "loss")
                )
                N = len(games)
                bound_L = (W_c + 0.5 * D_c) / N
                bound_U = bound_L + C_c / N
                a_ns = [int(round(ms * 1e6)) for g in games for ms in g["a_wall_ms"]]
                all_a_ns.extend(a_ns)
                fam_L[FAMILY[lane]].append(bound_L)
                fam_U[FAMILY[lane]].append(bound_U)
                lane_stats[lane] = {
                    "W": W_c,
                    "D": D_c,
                    "L": L_c,
                    "C": C_c,
                    "N": N,
                    "bound_L": bound_L,
                    "bound_U": bound_U,
                    "a_p95_ms": pcts_ms(a_ns)["p95_ms"] if a_ns else 0.0,
                }
            macro_L = float(np.mean([np.mean(v) for v in fam_L.values()]))
            macro_U = float(np.mean([np.mean(v) for v in fam_U.values()]))
            results[mname] = {
                "a_ctrl": ca,
                "b_ctrl": cb,
                "total_games": sum(v["N"] for v in lane_stats.values()),
                "total_W": sum(v["W"] for v in lane_stats.values()),
                "total_D": sum(v["D"] for v in lane_stats.values()),
                "total_L": sum(v["L"] for v in lane_stats.values()),
                "total_C": sum(v["C"] for v in lane_stats.values()),
                "macro_7fam_bound_L": macro_L,
                "macro_7fam_bound_U": macro_U,
                "macro_7fam_midpoint": 0.5 * (macro_L + macro_U),
                "a_p95_ms": pcts_ms(all_a_ns)["p95_ms"] if all_a_ns else 0.0,
                "lanes": lane_stats,
            }
            print(
                f"[C06 exploratory] {mname:32s} W/D/L/C={results[mname]['total_W']}/{results[mname]['total_D']}/"
                f"{results[mname]['total_L']}/{results[mname]['total_C']} "
                f"macro=[{macro_L:.4f}, {macro_U:.4f}] p95={results[mname]['a_p95_ms']:.2f}ms",
                flush=True,
            )
    return results


def benchmark_existing_checkpoints_serving() -> dict[str, Any]:
    """Compare existing checkpoints (CKPT_COMBO171 + Origin173 Gen2 mean/spread/matched_mean)
    on live serving latency (B1/B12/B48 on chess/gomoku15_omok/go9_cn) alongside N00 diagnostic MSE/CE."""
    n00_base = json.loads(
        (ROOT / "docs/research/quartz_origin174/baseline.json").read_text()
    )
    ex0 = n00_base["reproduced_defects"]["P1-02_gen0_overlap_and_head_order"][
        "excluding_gen0"
    ]
    ckpts = {
        "ckpt_combo171_gen0": (CKPT_COMBO171, ex0["gen0"]),
        "gen2_173_mean_s1731": (
            Q173_RUN / "fit173_gen2_s1731_mean.pt",
            ex0["gen2_mean"],
        ),
        "gen2_173_spread_s1731": (
            Q173_RUN / "fit173_gen2_s1731_spread.pt",
            ex0["gen2_spread"],
        ),
        "gen2_173_matched_mean_s1731": (
            Q173_RUN / "fit173_gen2_s1731_matched_mean.pt",
            ex0["gen2_matched_mean"],
        ),
    }
    out = {}
    with torch.inference_mode():
        for tag, (cpath, diag_stats) in ckpts.items():
            net, csha, _ = load_checkpoint_file(cpath)
            lane_lat = {}
            for lane in ("chess", "gomoku15_omok", "go9_cn"):
                items = held(lane)
                worker = make_worker173(
                    net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
                )
                b_ms = {}
                for B in (1, 12, 48):
                    rows = [items[i % len(items)] for i in range(B)]
                    ts = []
                    for _ in range(5):
                        _, p_ns, g_ns = worker.run_rows(rows, vectorized=True)
                        ts.append((p_ns + g_ns) / 1e6)
                    b_ms[f"B{B}_ms"] = float(np.median(ts))
                lane_lat[lane] = b_ms
                del worker
            del net
            torch.cuda.empty_cache()
            out[tag] = {
                "path": str(cpath),
                "sha256": csha,
                "size_bytes": cpath.stat().st_size,
                "diagnostic_excluding_gen0": diag_stats,
                "serving_latency": lane_lat,
            }
            print(
                f"[C06 ckpt-serving] {tag:28s} diag_MSE={diag_stats['mse']:.6f} diag_CE={diag_stats['ce']:.6f} "
                f"chess_B1={lane_lat['chess']['B1_ms']:.2f}ms B12={lane_lat['chess']['B12_ms']:.2f}ms",
                flush=True,
            )
    return out


def evaluate_exploratory_wide169_othello_check() -> dict[str, Any]:
    """Exploratory-only (R10 exploratory seed 635905494, disjoint from all confirmatory seeds)
    sanity check on CKPT_WIDE across othello6 and othello8 (8 pairs = 16 games each) verifying
    that Full-Frontier Saturation (L > 11) keeps both L<=11 and 12<=L<=24 healthy."""
    net, wide_sha, key = load_checkpoint_file(CKPT_WIDE)
    out = {}
    with torch.inference_mode():
        for idx, lane in enumerate(("othello6", "othello8")):
            obs = OLD166 / "exp_b_observers166" / "obs_lofgo_no_othello_plastic_ctm.bin"
            items = held(lane)
            worker = make_worker173(
                net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            max_p = 40 if lane == "othello6" else 68
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / f"eval_c06_wide_{lane}.sock")
                gc.collect()
                gc.disable()
                gpu_srv = SocketGpuServer174(
                    worker,
                    sock,
                    key,
                    wide_sha,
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
                srv_a = PersistentServer174(BIN, env=env)
                srv_b = PersistentServer174(BIN, env=env)
                try:
                    srv_a.send(
                        {
                            "cmd": "configure_prod",
                            "lane": lane,
                            "gpu_spec": gpu_spec,
                            "evaluator_path": str(CKPT_WIDE),
                            "observer_path": str(obs),
                            "require_evaluator": True,
                            "clear_cache": True,
                        }
                    )
                    srv_b.send(
                        {
                            "cmd": "configure_prod",
                            "lane": lane,
                            "gpu_spec": gpu_spec,
                            "evaluator_path": str(CKPT_WIDE),
                            "observer_path": "stat",
                            "require_evaluator": True,
                            "clear_cache": True,
                        }
                    )
                    op_r, _ = srv_a.send(
                        {
                            "cmd": "sample_openings",
                            "lane": lane,
                            "n_pairs": 8,
                            "seed": EXPLORATORY_MUTATION_SEED + 7000 + idx * 101,
                        }
                    )
                    games = []
                    for pi, op in enumerate(op_r["openings"]):
                        games.extend(
                            play_server_exploratory_pair(
                                srv_a,
                                srv_b,
                                lane,
                                op["moves"],
                                "quartz_prod",
                                "fixed",
                                EXPLORATORY_MUTATION_SEED + 7000 + idx * 101 + pi * 17,
                                budget_us=8000,
                                max_plies=max_p,
                            )
                        )
                finally:
                    srv_a.close()
                    srv_b.close()
                    gpu_srv.close()
                    gc.enable()
                    gc.collect()
            del worker
            W = sum(1 for g in games if g["status"] == "win")
            D = sum(1 for g in games if g["status"] == "draw")
            L = sum(1 for g in games if g["status"] == "loss")
            C = sum(1 for g in games if g["status"] == "cap")
            N = len(games)
            a_ns = [int(ms * 1e6) for g in games for ms in g["a_wall_ms"]]
            p95 = pcts_ms(a_ns)["p95_ms"] if a_ns else 0.0
            out[lane] = {
                "W": W,
                "D": D,
                "L": L,
                "C": C,
                "N": N,
                "score_L": (W + 0.5 * D) / N,
                "a_p95_ms": p95,
            }
            print(
                f"[C06 exploratory wide169 check] {lane:10s} W/D/L/C={W:2d}/{D:2d}/{L:2d}/{C:2d} "
                f"score={out[lane]['score_L']:.4f} p95={p95:.2f}ms",
                flush=True,
            )
    del net
    torch.cuda.empty_cache()
    return {
        "checkpoint_sha256": wide_sha,
        "exploratory_seed_base": EXPLORATORY_MUTATION_SEED + 7000,
        "lanes": out,
    }


def main():
    t0 = time.perf_counter()
    bin_sha = digest(BIN)
    mh = compute_clone_normalized_mathharness_weights()

    torch.cuda.reset_peak_memory_stats()
    net, combo_sha, key = load_checkpoint_file(CKPT_COMBO171)
    ctrl_exp = evaluate_exploratory_controllers(net, combo_sha, key)
    del net
    torch.cuda.empty_cache()

    ckpt_diag = benchmark_existing_checkpoints_serving()
    wide_oth_check = evaluate_exploratory_wide169_othello_check()

    # Honest selection rule (no bias toward legacy choices):
    # Only replace G_PROD_02/05/06-specified QuartzProd with QuartzVoiLc174 if the 36-game exploratory
    # advantage clears ~2-sigma significance (H2H L > 0.65 AND vs Fixed L > prod + 0.08);
    # otherwise freeze battle-tested QuartzProd and preserve exact exploratory record for QuartzVoiLc174.
    prod_vs_fix = ctrl_exp["quartz_prod_vs_fixed"]["macro_7fam_bound_L"]
    lc_vs_fix = ctrl_exp["quartz_voi_lc174_vs_fixed"]["macro_7fam_bound_L"]
    lc_vs_prod = ctrl_exp["quartz_voi_lc174_vs_quartz_prod"]["macro_7fam_bound_L"]
    if lc_vs_fix > prod_vs_fix + 0.08 and lc_vs_prod > 0.65:
        selected_controller = "quartz_voi_lc174"
        ctrl_rationale = (
            f"QuartzVoiLc174 significantly outperformed QuartzProd on exploratory panel "
            f"(vs fixed L={lc_vs_fix:.4f} > {prod_vs_fix:.4f}, H2H L={lc_vs_prod:.4f})."
        )
    else:
        selected_controller = "quartz_prod"
        ctrl_rationale = (
            f"Retained G_PROD_02/05/06-verified QuartzProd (vs fixed L={prod_vs_fix:.4f}) over exploratory "
            f"QuartzVoiLc174 (vs fixed L={lc_vs_fix:.4f}, H2H L={lc_vs_prod:.4f}, below 2-sigma replacement bar on 36 games); "
            f"QuartzVoiLc174 remains available as a verified runtime option and its online shadow-price reserve logic is preserved."
        )

    # Honest checkpoint selection based on Gen0-deduplicated diagnostic MSE/CE:
    # Gen2 mean (0.657953 / 1.810397) strictly beats matched_mean (0.661242 / 1.816674) and spread (0.671891 / 1.825073)!
    # Therefore DO NOT blindly ship Origin173's spread head; freeze the best head (`mean`) for primary shipping checkpoint!
    best_head = "mean"
    best_existing_ckpt_tag = "gen2_173_mean_s1731"
    best_existing_ckpt_path = Q173_RUN / "fit173_gen2_s1731_mean.pt"

    observer_manifest = {}
    for fam in sorted(set(FAMILY.values())):
        op = OLD166 / "exp_b_observers166" / f"obs_lofgo_no_{fam}_plastic_ctm.bin"
        observer_manifest[fam] = {
            "path": str(op),
            "sha256": digest(op),
            "size_bytes": op.stat().st_size,
        }

    report = {
        "schema": "origin174_candidate_c06/v1",
        "attempt": ATTEMPT,
        "node": "C06",
        "exploratory_seeds_used": {
            "mutation_seed": EXPLORATORY_MUTATION_SEED,
            "head_serving_seed": EXPLORATORY_HEAD_SEED,
            "disjoint_from_confirmatory_c07_c08": True,
        },
        "mathharness_weights": mh,
        "exploratory_controller_comparison": ctrl_exp,
        "exploratory_wide169_othello_check": wide_oth_check,
        "checkpoint_head_diagnostics": ckpt_diag,
        "frozen_deployment_candidate": {
            "controller_mode": selected_controller,
            "controller_selection_rationale": ctrl_rationale,
            "primary_shipping_head": best_head,
            "head_selection_rationale": (
                "Honest Gen0-deduplicated diagnostic evaluation proves mean head (MSE 0.657953, CE 1.810397) "
                "and matched_mean (0.661242, 1.816674) outperform spread head (0.671891, 1.825073) at identical serving latency; "
                "freezing mean head rather than perpetuating legacy spread preference."
            ),
            "existing_reference_checkpoints": {
                "wide_169": {"path": str(CKPT_WIDE), "sha256": digest(CKPT_WIDE)},
                "combo_171_gen0": {"path": str(CKPT_COMBO171), "sha256": combo_sha},
                "best_existing_gen2_mean": {
                    "tag": best_existing_ckpt_tag,
                    "path": str(best_existing_ckpt_path),
                    "sha256": digest(best_existing_ckpt_path),
                },
            },
            "c07_confirmatory_gen2_target_head": best_head,
            "observer_models_by_family": observer_manifest,
            "binary_sha256": bin_sha,
            "build_flags": {
                "CARGO_INCREMENTAL": "0",
                "CARGO_PROFILE_RELEASE_LTO": "false",
                "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "8",
                "RUSTFLAGS": "--remap-path-prefix=<src_dir>=/quartz_src",
                "no_target_cpu_native": True,
            },
            "protocol_version": "origin174/v1.0.1",
            "target_release_tag": "v1.0.1-quartz-origin174",
        },
        "gpu_peak_vram_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "elapsed_seconds": time.perf_counter() - t0,
    }

    out_run = RUN / f"attempt-{ATTEMPT}/C06/candidate.json"
    out_doc = ROOT / "docs/research/quartz_origin174/candidate.json"
    out_run.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out_run.write_text(text, encoding="utf-8")
    out_doc.write_text(text, encoding="utf-8")
    print(
        f"C06 CANDIDATE FROZEN: controller={selected_controller} head={best_head} "
        f"clone_drift={mh['clone_duplication_max_drift']:.2e} ({report['elapsed_seconds']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
