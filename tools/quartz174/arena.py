"""Origin174 C08: Confirmatory 2,560-game 6-suite server arena (`mcts_demo --server` unified
deployment path, HardBudget 8000 us, full-history Chess/Go9/Gomoku15 termination, strict
win/draw/loss/cap/timeout/error separation, cryptographic dual-arm evaluator verification,
Manski [L,U] bounds, 10,000-resample paired cluster bootstrap, weighted Hoeffding sequential bound
alpha_1=0.025, per-evaluator BT-MLE Elo) + G_PROD_07 independent rules & 8-engine oracles."""

from __future__ import annotations

from collections import defaultdict
import gc
import gzip
import hashlib
import hmac
import io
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
# v1.1.0: run and raw-evidence roots can be redirected (the defaults are the Origin174 paths).
RUN = Path(
    os.environ.get(
        "QUARTZ174_RUN",
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run",
    )
)
ATTEMPT = int(os.environ.get("QUARTZ174_ATTEMPT", "1"))
HOEFFDING_K = ATTEMPT
ALPHA_K = 0.05 / (HOEFFDING_K * (HOEFFDING_K + 1))
EXT_RAW = Path(
    os.environ.get(
        "QUARTZ174_EXT_RUN", "/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run"
    )
) / ("c08_arena" if ATTEMPT == 1 else f"c08_arena_a{ATTEMPT}")
BIN = Path(os.environ.get("QUARTZ174_BIN", str(RUN / "target/release/mcts_demo")))
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"

os.environ["Q173_BIN"] = str(BIN)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from common173 import (
    ALL_LANES,
    CKPT_COMBO171,
    CKPT_WIDE,
    DOC171,
    DOC172,
    EXT_RT,
    FAMILY,
    OLD166,
    digest,
)  # noqa: E402
from engines_and_server173 import run_oracles_g_prod_07  # noqa: E402
from infer169 import held  # noqa: E402
from latency170 import pcts_ms  # noqa: E402
from quartz.elo import fit_bradley_terry_elo, paired_or_trinomial_score_stats  # noqa: E402
from tools.quartz174.parity import GAME_NAME_FOR_SERVER, PersistentServer174  # noqa: E402
from tools.quartz174.worker174 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer174,
    load_checkpoint_file,
    make_worker173,
)

BUDGET_US = 8000
RAPFI_EXE = EXT_RT / "rapfi_nnue" / "pbrain-rapfi"
RAPFI_WEIGHT = EXT_RT / "rapfi_nnue" / "mix9svqfreestyle_bsmix.bin.lz4"
ALL_FAMILIES = ("tictactoe", "othello", "connect4", "hex", "chess", "gomoku", "go")

PRIMARY_MAX_PLIES = {
    "tictactoe": 9,
    "othello6": 40,
    "othello8": 68,
    "gravity_connect4": 42,
    "hex5": 26,
    "chess": 450,
    "gomoku7": 49,
    "gomoku15_omok": 225,
    "gomoku15_free": 225,
    "gomoku15_free_fair": 225,
    "go9_cn": 400,
}

CONTINUATION_EXTRA_PLIES = {
    "chess": 200,
    "go9_cn": 200,
}


def derive_attempt_seed(
    protocol_sha: str, seeds: dict[str, Any], key: str, attempt: int
) -> int:
    if attempt == 1:
        return int(seeds[key])
    mac = hmac.new(
        protocol_sha.encode("utf-8"),
        f"origin174/attempt-{attempt}/{key}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(mac[:4], "big") & 0x3FFFFFFF


def stable_lane_offset(lane: str) -> int:
    """Process-independent per-lane seed offset (v1.1.0, audit F6).

    Origin174 used ``abs(hash(lane)) % 100000``; Python salts ``str`` hashes per process, so the
    per-lane bootstrap intervals could not be reproduced from the recorded seed.
    """
    return (
        int.from_bytes(hashlib.sha256(lane.encode("utf-8")).digest()[:8], "big")
        % 100000
    )


def opening_clusters(pair_records: list[dict[str, Any]]) -> list[str]:
    """Cluster key of each pair: its ``opening_hash`` (v1.1.0, audit F2).

    Pairs that replay the same opening are not independent, so the opening is the resampling
    and Hoeffding unit. A record without ``opening_hash`` forms a cluster of its own.
    """
    keys: list[str] = []
    for i, pr in enumerate(pair_records):
        oh = pr.get("opening_hash")
        keys.append(
            f"opening:{oh}" if oh is not None else f"pair:{pr.get('pair_id', i)}:{i}"
        )
    return keys


def compute_manski_and_hoeffding(
    pair_records: list[dict[str, Any]],
    *,
    k: int = 1,
    alpha_k: float = 0.025,
    n_boot: int = 10_000,
    boot_seed: int = 17408,
) -> dict[str, Any]:
    """Compute per-lane -> per-family -> 7-family uniform Manski [L, U] bounds,
    10,000-resample opening-cluster bootstrap CIs, and weighted Hoeffding lower bound.

    v1.1.0: pairs sharing an ``opening_hash`` are pooled into one cluster for both the
    bootstrap and the Hoeffding weights (Origin174 resampled pairs as if every pair had a
    distinct opening). With one pair per opening the results equal the Origin174 ones.
    Raises ValueError on evaluator mismatch, broken pairs, or zero-terminal lane."""
    if not pair_records:
        raise ValueError("empty_pair_records")

    by_lane: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pair_records:
        if rec.get("arm_a_eval_sha256") != rec.get("arm_b_eval_sha256"):
            raise ValueError(
                f"evaluator_mismatch: lane={rec.get('lane')} a={rec.get('arm_a_eval_sha256')} b={rec.get('arm_b_eval_sha256')}"
            )
        if len(rec.get("games", [])) != 2:
            raise ValueError(
                f"broken_pair: lane={rec.get('lane')} pair_id={rec.get('pair_id')}"
            )
        g0, g1 = rec["games"]
        if {g0["a_player"], g1["a_player"]} != {-1, 1}:
            raise ValueError(
                f"broken_color_swap: lane={rec.get('lane')} pair_id={rec.get('pair_id')}"
            )
        by_lane[rec["lane"]].append(rec)

    lanes_present = sorted(by_lane.keys())
    fams_present = sorted({FAMILY.get(l, "gomoku") for l in lanes_present})
    fam_lanes: dict[str, list[str]] = defaultdict(list)
    for l in lanes_present:
        fam_lanes[FAMILY.get(l, "gomoku")].append(l)

    lane_metrics: dict[str, Any] = {}
    pair_x_lo: dict[str, np.ndarray] = {}
    pair_x_mid: dict[str, np.ndarray] = {}
    clu_n: dict[str, np.ndarray] = {}
    clu_lo: dict[str, np.ndarray] = {}
    clu_mid: dict[str, np.ndarray] = {}
    hoeff_weights: list[float] = []
    hoeff_scores_lo: list[float] = []
    hoeff_scores_mid: list[float] = []
    zero_terminal_lanes: list[str] = []

    for lane in lanes_present:
        precs = by_lane[lane]
        fam = FAMILY.get(lane, "gomoku")
        w_pair = 1.0 / (len(fams_present) * len(fam_lanes[fam]) * len(precs))
        W_c = D_c = L_c = C_c = T_c = E_c = 0
        xs_lo = []
        xs_mid = []
        for pr in precs:
            g_lo = []
            g_mid = []
            for g in pr["games"]:
                st = g["status"]
                if st == "win":
                    W_c += 1
                    g_lo.append(1.0)
                    g_mid.append(1.0)
                elif st == "draw":
                    D_c += 1
                    g_lo.append(0.5)
                    g_mid.append(0.5)
                elif st == "loss":
                    L_c += 1
                    g_lo.append(0.0)
                    g_mid.append(0.0)
                elif st == "cap":
                    C_c += 1
                    g_lo.append(0.0)
                    g_mid.append(0.5)
                elif st == "timeout":
                    T_c += 1
                    g_lo.append(0.0)
                    g_mid.append(0.5)
                else:
                    E_c += 1
                    g_lo.append(0.0)
                    g_mid.append(0.5)
            xl = float(np.mean(g_lo))
            xm = float(np.mean(g_mid))
            xs_lo.append(xl)
            xs_mid.append(xm)

        keys = opening_clusters(precs)
        uniq = list(dict.fromkeys(keys))
        where = {k: j for j, k in enumerate(uniq)}
        n_c = np.zeros(len(uniq), dtype=np.float64)
        s_lo = np.zeros(len(uniq), dtype=np.float64)
        s_mid = np.zeros(len(uniq), dtype=np.float64)
        for key, xl, xm in zip(keys, xs_lo, xs_mid):
            j = where[key]
            n_c[j] += 1.0
            s_lo[j] += xl
            s_mid[j] += xm
        clu_n[lane], clu_lo[lane], clu_mid[lane] = n_c, s_lo, s_mid
        for j in range(len(uniq)):
            hoeff_weights.append(w_pair * n_c[j])
            hoeff_scores_lo.append(s_lo[j] / n_c[j])
            hoeff_scores_mid.append(s_mid[j] / n_c[j])

        N = W_c + D_c + L_c + C_c + T_c + E_c
        cens = C_c + T_c + E_c
        term = W_c + D_c + L_c
        if term == 0:
            zero_terminal_lanes.append(lane)
        bL = (W_c + 0.5 * D_c) / N
        bU = bL + cens / N
        mid = 0.5 * (bL + bU)
        pair_x_lo[lane] = np.asarray(xs_lo, dtype=np.float64)
        pair_x_mid[lane] = np.asarray(xs_mid, dtype=np.float64)

        # Per-lane opening-cluster bootstrap 95% CI on capped midpoint & lower bound
        rng_l = np.random.default_rng(boot_seed + stable_lane_offset(lane))
        idx_l = rng_l.integers(0, len(n_c), size=(n_boot, len(n_c)))
        den_l = n_c[idx_l].sum(axis=1)
        b_mid_l = s_mid[idx_l].sum(axis=1) / den_l
        b_lo_l = s_lo[idx_l].sum(axis=1) / den_l
        ci95_mid = [
            float(np.quantile(b_mid_l, 0.025)),
            float(np.quantile(b_mid_l, 0.975)),
        ]
        ci95_lo = [float(np.quantile(b_lo_l, 0.025)), float(np.quantile(b_lo_l, 0.975))]

        # Origin165 R08 G6 per-lane failure check: score < 0.40 or upper95 < 0.50
        lane_failed = (mid < 0.40) or (ci95_mid[1] < 0.50)

        elo_st = paired_or_trinomial_score_stats(
            W_c, D_c + cens, L_c, pair_scores=xs_mid
        )
        lane_metrics[lane] = {
            "family": fam,
            "pairs": len(precs),
            "opening_clusters": len(uniq),
            "max_pairs_per_opening": int(n_c.max()),
            "games": N,
            "W": W_c,
            "D": D_c,
            "L": L_c,
            "C_cap": C_c,
            "timeout": T_c,
            "error": E_c,
            "censored_total": cens,
            "terminal_games": term,
            "terminal_rate": term / N,
            "bound_L": bL,
            "bound_U": bU,
            "capped_midpoint": mid,
            "pair_bootstrap95_mid": ci95_mid,
            "pair_bootstrap95_L": ci95_lo,
            "g6_lane_failed": lane_failed,
            "elo_delta": elo_st.elo_delta,
            "elo_ci95": [elo_st.elo_ci[0], elo_st.elo_ci[1]],
        }

    # Family-level & uniform macro means
    fam_summary = {}
    for fam in fams_present:
        ls = fam_lanes[fam]
        fam_summary[fam] = {
            "lanes": ls,
            "bound_L": float(np.mean([lane_metrics[l]["bound_L"] for l in ls])),
            "bound_U": float(np.mean([lane_metrics[l]["bound_U"] for l in ls])),
            "capped_midpoint": float(
                np.mean([lane_metrics[l]["capped_midpoint"] for l in ls])
            ),
        }
    macro_L = float(np.mean([fam_summary[f]["bound_L"] for f in fams_present]))
    macro_U = float(np.mean([fam_summary[f]["bound_U"] for f in fams_present]))
    macro_mid = float(
        np.mean([fam_summary[f]["capped_midpoint"] for f in fams_present])
    )

    # 10,000-resample paired opening-cluster bootstrap across families
    rng = np.random.default_rng(boot_seed)
    boot_macro_L = np.zeros(n_boot, dtype=np.float64)
    boot_macro_mid = np.zeros(n_boot, dtype=np.float64)
    for fam in fams_present:
        ls = fam_lanes[fam]
        fam_bL = np.zeros(n_boot, dtype=np.float64)
        fam_bM = np.zeros(n_boot, dtype=np.float64)
        for l in ls:
            n_arr, lo_arr, mid_arr = clu_n[l], clu_lo[l], clu_mid[l]
            idx = rng.integers(0, len(n_arr), size=(n_boot, len(n_arr)))
            den = n_arr[idx].sum(axis=1)
            fam_bL += (lo_arr[idx].sum(axis=1) / den) / len(ls)
            fam_bM += (mid_arr[idx].sum(axis=1) / den) / len(ls)
        boot_macro_L += fam_bL / len(fams_present)
        boot_macro_mid += fam_bM / len(fams_present)

    # Weighted Hoeffding sequential bound (METHODS.md §3)
    w_arr = np.asarray(hoeff_weights, dtype=np.float64)
    x_lo_arr = np.asarray(hoeff_scores_lo, dtype=np.float64)
    x_mid_arr = np.asarray(hoeff_scores_mid, dtype=np.float64)
    assert abs(float(w_arr.sum()) - 1.0) <= 1e-9, w_arr.sum()
    sum_w2 = float(np.sum(w_arr * w_arr))
    n_eff = 1.0 / sum_w2
    hoeff_rad = math.sqrt(0.5 * math.log(1.0 / alpha_k) * sum_w2)
    hoeff_mean_L = float(np.sum(w_arr * x_lo_arr))
    hoeff_mean_mid = float(np.sum(w_arr * x_mid_arr))
    hoeff_lower_L = hoeff_mean_L - hoeff_rad
    hoeff_lower_mid = hoeff_mean_mid - hoeff_rad

    return {
        "families_count": len(fams_present),
        "lanes_count": len(lanes_present),
        "zero_terminal_lanes": zero_terminal_lanes,
        "all_lanes_have_terminal": len(zero_terminal_lanes) == 0,
        "total_games": sum(v["games"] for v in lane_metrics.values()),
        "total_W": sum(v["W"] for v in lane_metrics.values()),
        "total_D": sum(v["D"] for v in lane_metrics.values()),
        "total_L": sum(v["L"] for v in lane_metrics.values()),
        "total_C_cap": sum(v["C_cap"] for v in lane_metrics.values()),
        "total_timeout": sum(v["timeout"] for v in lane_metrics.values()),
        "total_error": sum(v["error"] for v in lane_metrics.values()),
        "macro_bound_L": macro_L,
        "macro_bound_U": macro_U,
        "macro_capped_midpoint": macro_mid,
        "cluster_unit": "opening_hash",
        "cluster_bootstrap_10k": {
            "resamples": n_boot,
            "bound_L_ci95": [
                float(np.quantile(boot_macro_L, 0.025)),
                float(np.quantile(boot_macro_L, 0.975)),
            ],
            "capped_midpoint_ci95": [
                float(np.quantile(boot_macro_mid, 0.025)),
                float(np.quantile(boot_macro_mid, 0.975)),
            ],
        },
        "weighted_hoeffding_sequential": {
            "units": int(len(w_arr)),
            "k": k,
            "alpha_k": alpha_k,
            "n_eff": n_eff,
            "half_width": hoeff_rad,
            "weighted_mean_L": hoeff_mean_L,
            "lower_bound_L": hoeff_lower_L,
            "superiority_certified_L_gt_half": bool(hoeff_lower_L > 0.5),
            "weighted_mean_mid": hoeff_mean_mid,
            "lower_bound_mid": hoeff_lower_mid,
            "superiority_certified_mid_gt_half": bool(hoeff_lower_mid > 0.5),
        },
        "per_lane_failures": [
            {
                "lane": l,
                "score": lane_metrics[l]["capped_midpoint"],
                "upper95": lane_metrics[l]["pair_bootstrap95_mid"][1],
            }
            for l in lanes_present
            if lane_metrics[l]["g6_lane_failed"]
        ],
        "per_family": fam_summary,
        "per_lane": lane_metrics,
    }


def play_confirmatory_pair_on_server(
    srv_a: PersistentServer174,
    srv_b: PersistentServer174,
    *,
    lane: str,
    server_game: str,
    pair_id: int,
    opening: dict[str, Any],
    ctrl_a: str,
    ctrl_b: str,
    expected_eval_sha: str,
    expected_obs_sha_a: str | None,
    expected_obs_sha_b: str | None,
    seed: int,
    budget_us: int = BUDGET_US,
    evaluator_arg: str | None = None,
) -> dict[str, Any]:
    """Play one color-swapped pair on `mcts_demo --server` to genuine terminal outcome,
    preserving full move history, verifying evaluator/observer SHA-256 on every arm,
    and strictly separating win/draw/loss/cap/timeout/error."""
    base_max = PRIMARY_MAX_PLIES[lane]
    ext_max = base_max + CONTINUATION_EXTRA_PLIES.get(lane, 0)
    games_out = []

    for swap in (False, True):
        srv_a.send({"cmd": "configure_prod", "clear_cache": True})
        srv_b.send({"cmd": "configure_prod", "clear_cache": True})
        moves = list(opening["moves"])
        cur_player = int(opening["next_player"])
        a_player = -1 if swap else 1
        ply = len(moves)
        status = "cap"
        outcome_p1 = 0.0
        used_continuation = False
        a_wall_ns: list[int] = []
        b_wall_ns: list[int] = []
        b0_a = b0_b = dl_a = dl_b = gpu_blks_a = focus_a = 0
        obs_sha_seen_a = None
        obs_sha_seen_b = None
        eval_sha_seen_a = None
        eval_sha_seen_b = None

        while ply < ext_max:
            if ply == base_max:
                used_continuation = True
            is_a = cur_player == a_player
            srv = srv_a if is_a else srv_b
            ctrl = ctrl_a if is_a else ctrl_b
            req: dict[str, Any] = {
                "cmd": "move",
                "game": server_game,
                "moves": moves,
                "controller_mode": ctrl,
                "budget_us": budget_us,
                "hard_budget": True,
                "require_evaluator": True,
                "seed": int(
                    (seed ^ (pair_id * 1009) ^ (int(swap) * 7919) ^ ply) & 0x7FFFFFFF
                ),
            }
            if evaluator_arg:
                req["evaluator"] = evaluator_arg
            resp, _ = srv.send(req)
            if "error" in resp:
                status = "error"
                break
            # Cryptographic evaluator & observer identity check on live serving path!
            if (
                resp.get("evaluator_loaded") is not True
                or resp.get("evaluator_sha256") != expected_eval_sha
            ):
                raise RuntimeError(
                    f"Live evaluator SHA mismatch on lane={lane} pair={pair_id}: "
                    f"got={resp.get('evaluator_sha256')} expected={expected_eval_sha}"
                )
            if is_a:
                eval_sha_seen_a = resp.get("evaluator_sha256")
                obs_sha_seen_a = resp.get("observer_sha256")
                if expected_obs_sha_a and obs_sha_seen_a != expected_obs_sha_a:
                    raise RuntimeError(
                        f"Observer A SHA mismatch: {obs_sha_seen_a} != {expected_obs_sha_a}"
                    )
                a_wall_ns.append(int(round(float(resp["wall_ms"]) * 1e6)))
                if resp.get("block0_overrun"):
                    b0_a += 1
                if resp.get("deadline_miss"):
                    dl_a += 1
                gpu_blks_a += int(resp.get("gpu_blocks", 0))
                focus_a += int(resp.get("focus_blocks", 0))
            else:
                eval_sha_seen_b = resp.get("evaluator_sha256")
                obs_sha_seen_b = resp.get("observer_sha256")
                if expected_obs_sha_b and obs_sha_seen_b != expected_obs_sha_b:
                    raise RuntimeError(
                        f"Observer B SHA mismatch: {obs_sha_seen_b} != {expected_obs_sha_b}"
                    )
                b_wall_ns.append(int(round(float(resp["wall_ms"]) * 1e6)))
                if resp.get("block0_overrun"):
                    b0_b += 1
                if resp.get("deadline_miss"):
                    dl_b += 1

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

        games_out.append(
            {
                "swap": swap,
                "a_player": a_player,
                "status": status,
                "outcome_p1": outcome_p1,
                "plies": ply,
                "used_continuation": used_continuation,
                "a_moves": len(a_wall_ns),
                "b_moves": len(b_wall_ns),
                "a_wall_ns": a_wall_ns,
                "b_wall_ns": b_wall_ns,
                "b0_a": b0_a,
                "b0_b": b0_b,
                "dl_a": dl_a,
                "dl_b": dl_b,
                "gpu_blocks_a": gpu_blks_a,
                "focus_blocks_a": focus_a,
                "eval_sha_a": eval_sha_seen_a,
                "eval_sha_b": eval_sha_seen_b,
                "moves": moves,
            }
        )

    return {
        "lane": lane,
        "pair_id": pair_id,
        "opening_hash": opening["opening_hash"],
        "open_plies": opening["open_plies"],
        "a_ctrl": ctrl_a,
        "b_ctrl": ctrl_b,
        "arm_a_eval_sha256": expected_eval_sha,
        "arm_b_eval_sha256": expected_eval_sha,
        "games": games_out,
    }


def run_weight_swap_negative_test(ckpt_a: Path, ckpt_b: Path) -> dict[str, Any]:
    """Verify that attaching a GPU worker serving `ckpt_a` while declaring `evaluator_path=ckpt_b`
    is immediately rejected by `mcts_demo --server` `configure_prod` with cryptographic SHA mismatch."""
    net_a, sha_a, key_a = load_checkpoint_file(ckpt_a)
    sha_b = digest(ckpt_b)
    assert sha_a != sha_b, "Negative weight-swap test requires two distinct checkpoints"
    items = held("tictactoe")
    worker = make_worker173(
        net_a, "tictactoe", items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
    )
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        sock = str(Path(td) / "swap_neg.sock")
        gpu_srv = SocketGpuServer174(
            worker, sock, key_a, sha_a, bin_in=True, bin_out=True, vectorized=True
        )
        srv = PersistentServer174(BIN, env={"QUARTZ174_REQUIRE_EVALUATOR": "1"})
        try:
            resp, _ = srv.send(
                {
                    "cmd": "configure_prod",
                    "lane": "tictactoe",
                    "gpu_spec": f"bin_io_fast_unix:{sock}",
                    "evaluator_path": str(ckpt_b),
                    "require_evaluator": True,
                }
            )
        finally:
            srv.close()
            gpu_srv.close()
    del worker, net_a
    torch.cuda.empty_cache()
    rejected = (
        resp.get("error_code") == "configure_prod_failed"
        and "mismatch" in str(resp.get("error", "")).lower()
    )
    assert rejected, f"Expected cryptographic weight-swap rejection, got: {resp}"
    return {
        "worker_ckpt_sha256": sha_a,
        "declared_ckpt_sha256": sha_b,
        "rejected": True,
        "error_code": resp.get("error_code"),
        "error": resp.get("error"),
    }


def run_gpu_suite_on_server(
    suite_id: str,
    ckpt_path: Path,
    n_pairs_per_lane: int,
    base_seed: int,
    a_ctrl: str,
    a_obs_kind: str,
    b_ctrl: str,
    b_obs_kind: str,
) -> dict[str, Any]:
    cache_file = EXT_RAW / f"{suite_id}.json"
    bin_sha = digest(BIN)
    ckpt_sha_disk = digest(ckpt_path)
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if (
            cached.get("binary_sha256") == bin_sha
            and cached.get("checkpoint_sha256") == ckpt_sha_disk
            and cached.get("base_seed") == base_seed
            and cached.get("a_ctrl") == a_ctrl
            and cached.get("b_ctrl") == b_ctrl
        ):
            print(
                f"[C08 cache-hit] {suite_id} verified SHA match ({bin_sha[:12]})",
                flush=True,
            )
            return cached

    t0_suite = time.perf_counter()
    net, ckpt_sha, key = load_checkpoint_file(ckpt_path)
    assert ckpt_sha == ckpt_sha_disk
    all_pairs: list[dict[str, Any]] = []
    lane_timing: dict[str, Any] = {}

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
            lane_pairs = []
            a_ns_lane: list[int] = []
            b_ns_lane: list[int] = []
            b0_a = b0_b = dl_a = dl_b = gpu_blks_a = focus_a = 0
            t0_l = time.perf_counter()

            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / f"eval_{suite_id}_{lane}.sock")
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
                    ca_r, _ = srv_a.send(
                        {
                            "cmd": "configure_prod",
                            "lane": lane,
                            "gpu_spec": gpu_spec,
                            "evaluator_path": str(ckpt_path),
                            "observer_path": str(obs)
                            if a_obs_kind != "stat"
                            else "stat",
                            "require_evaluator": True,
                            "clear_cache": True,
                        }
                    )
                    cb_r, _ = srv_b.send(
                        {
                            "cmd": "configure_prod",
                            "lane": lane,
                            "gpu_spec": gpu_spec,
                            "evaluator_path": str(ckpt_path),
                            "observer_path": str(obs)
                            if b_obs_kind != "stat"
                            else "stat",
                            "require_evaluator": True,
                            "clear_cache": True,
                        }
                    )
                    assert (
                        ca_r.get("configured")
                        and ca_r.get("evaluator_sha256") == ckpt_sha
                    ), ca_r
                    assert (
                        cb_r.get("configured")
                        and cb_r.get("evaluator_sha256") == ckpt_sha
                    ), cb_r

                    seed_l = int(base_seed + idx * 131)
                    op_r, _ = srv_a.send(
                        {
                            "cmd": "sample_openings",
                            "lane": lane,
                            "n_pairs": n_pairs_per_lane,
                            "seed": seed_l,
                        }
                    )
                    openings = op_r["openings"]
                    assert len(openings) == n_pairs_per_lane

                    for pi, op in enumerate(openings):
                        pr = play_confirmatory_pair_on_server(
                            srv_a,
                            srv_b,
                            lane=lane,
                            server_game=GAME_NAME_FOR_SERVER[lane],
                            pair_id=pi,
                            opening=op,
                            ctrl_a=a_ctrl,
                            ctrl_b=b_ctrl,
                            expected_eval_sha=ckpt_sha,
                            expected_obs_sha_a=obs_sha
                            if a_obs_kind != "stat"
                            else None,
                            expected_obs_sha_b=obs_sha
                            if b_obs_kind != "stat"
                            else None,
                            seed=seed_l,
                            budget_us=BUDGET_US,
                            evaluator_arg="gpu",
                        )
                        lane_pairs.append(pr)
                        for g in pr["games"]:
                            a_ns_lane.extend(g["a_wall_ns"])
                            b_ns_lane.extend(g["b_wall_ns"])
                            b0_a += g["b0_a"]
                            b0_b += g["b0_b"]
                            dl_a += g["dl_a"]
                            dl_b += g["dl_b"]
                            gpu_blks_a += g["gpu_blocks_a"]
                            focus_a += g["focus_blocks_a"]
                finally:
                    srv_a.close()
                    srv_b.close()
                    gpu_srv.close()
                    gc.enable()
                    gc.collect()
            del worker
            dt_l = time.perf_counter() - t0_l
            am = (
                pcts_ms(a_ns_lane)
                if a_ns_lane
                else {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "over8": 0}
            )
            bm = (
                pcts_ms(b_ns_lane)
                if b_ns_lane
                else {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "over8": 0}
            )
            gt12_l = sum(1 for x in (a_ns_lane + b_ns_lane) if x > 12_000_000)
            lane_timing[lane] = {
                "seconds": dt_l,
                "a_move": am,
                "b_move": bm,
                "gt12_count": gt12_l,
                "b0_overruns_a": b0_a,
                "b0_overruns_b": b0_b,
                "deadline_misses_a": dl_a,
                "deadline_misses_b": dl_b,
                "gpu_blocks_a": gpu_blks_a,
                "focus_blocks_a": focus_a,
            }
            all_pairs.extend(lane_pairs)

            W_l = sum(1 for p in lane_pairs for g in p["games"] if g["status"] == "win")
            D_l = sum(
                1 for p in lane_pairs for g in p["games"] if g["status"] == "draw"
            )
            L_l = sum(
                1 for p in lane_pairs for g in p["games"] if g["status"] == "loss"
            )
            C_l = sum(
                1
                for p in lane_pairs
                for g in p["games"]
                if g["status"] not in ("win", "draw", "loss")
            )
            print(
                f"[C08 {suite_id}] {lane:16s} W/D/L/C={W_l:2d}/{D_l:2d}/{L_l:2d}/{C_l:2d} "
                f"p95={am['p95_ms']:.2f}/{bm['p95_ms']:.2f}ms gt12={gt12_l} b0={b0_a}/{b0_b} ({dt_l:.1f}s)",
                flush=True,
            )

    del net
    torch.cuda.empty_cache()

    # Strip per-move wall_ns arrays from cached pair summary to keep suite JSON compact while saving full moves
    compact_pairs = []
    for p in all_pairs:
        cp = dict(p)
        cp["games"] = [
            {k: v for k, v in g.items() if k not in ("a_wall_ns", "b_wall_ns")}
            for g in p["games"]
        ]
        compact_pairs.append(cp)

    stats = compute_manski_and_hoeffding(
        compact_pairs,
        k=HOEFFDING_K,
        alpha_k=ALPHA_K,
        n_boot=10_000,
        boot_seed=base_seed % 100000,
    )
    suite_obj = {
        "suite_id": suite_id,
        "evaluator_kind": "shared_nn_socket_server174",
        "binary_sha256": bin_sha,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_name": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "base_seed": base_seed,
        "a_ctrl": a_ctrl,
        "b_ctrl": b_ctrl,
        "n_pairs_per_lane": n_pairs_per_lane,
        "elapsed_seconds": time.perf_counter() - t0_suite,
        "stats": stats,
        "lane_timing": lane_timing,
        "pairs": compact_pairs,
    }
    cache_file.write_text(json.dumps(suite_obj) + "\n", encoding="utf-8")
    return suite_obj


def run_rapfi_suite_on_server(
    suite_id: str,
    lane_key: str,
    opening_lane: str,
    n_pairs: int,
    base_seed: int,
    a_ctrl: str,
    b_ctrl: str,
) -> dict[str, Any]:
    cache_file = EXT_RAW / f"{suite_id}.json"
    bin_sha = digest(BIN)
    exe_sha = digest(RAPFI_EXE)
    wt_sha = digest(RAPFI_WEIGHT)
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if (
            cached.get("binary_sha256") == bin_sha
            and cached.get("rapfi_weight_sha256") == wt_sha
            and cached.get("base_seed") == base_seed
            and cached.get("a_ctrl") == a_ctrl
            and cached.get("b_ctrl") == b_ctrl
        ):
            print(f"[C08 cache-hit] {suite_id} verified SHA match", flush=True)
            return cached

    t0 = time.perf_counter()
    obs = OLD166 / "exp_b_observers166" / "obs_lofgo_no_gomoku_plastic_ctm.bin"
    obs_sha = digest(obs)
    env = {"QUARTZ174_REQUIRE_EVALUATOR": "1", "QUARTZ173_PROD": "1"}
    srv_a = PersistentServer174(BIN, env=env)
    srv_b = PersistentServer174(BIN, env=env)
    all_pairs = []
    a_ns: list[int] = []
    b_ns: list[int] = []
    b0_a = b0_b = dl_a = dl_b = focus_a = 0
    try:
        ca_r, _ = srv_a.send(
            {
                "cmd": "configure_prod",
                "rapfi_exe": str(RAPFI_EXE),
                "rapfi_weight": str(RAPFI_WEIGHT),
                "observer_path": str(obs),
                "require_evaluator": True,
                "clear_cache": True,
            }
        )
        cb_r, _ = srv_b.send(
            {
                "cmd": "configure_prod",
                "rapfi_exe": str(RAPFI_EXE),
                "rapfi_weight": str(RAPFI_WEIGHT),
                "observer_path": "stat",
                "require_evaluator": True,
                "clear_cache": True,
            }
        )
        assert ca_r.get("configured") and ca_r.get("evaluator_sha256") == wt_sha, ca_r
        assert cb_r.get("configured") and cb_r.get("evaluator_sha256") == wt_sha, cb_r

        op_r, _ = srv_a.send(
            {
                "cmd": "sample_openings",
                "lane": opening_lane,
                "n_pairs": n_pairs,
                "seed": base_seed,
            }
        )
        openings = op_r["openings"]
        assert len(openings) == n_pairs
        for pi, op in enumerate(openings):
            pr = play_confirmatory_pair_on_server(
                srv_a,
                srv_b,
                lane=lane_key,
                server_game="gomoku15_free",
                pair_id=pi,
                opening=op,
                ctrl_a=a_ctrl,
                ctrl_b=b_ctrl,
                expected_eval_sha=wt_sha,
                expected_obs_sha_a=obs_sha,
                expected_obs_sha_b=None,
                seed=base_seed,
                budget_us=BUDGET_US,
                evaluator_arg="rapfi",
            )
            all_pairs.append(pr)
            for g in pr["games"]:
                a_ns.extend(g["a_wall_ns"])
                b_ns.extend(g["b_wall_ns"])
                b0_a += g["b0_a"]
                b0_b += g["b0_b"]
                dl_a += g["dl_a"]
                dl_b += g["dl_b"]
                focus_a += g["focus_blocks_a"]
    finally:
        srv_a.close()
        srv_b.close()

    dt = time.perf_counter() - t0
    compact_pairs = []
    for p in all_pairs:
        cp = dict(p)
        cp["games"] = [
            {k: v for k, v in g.items() if k not in ("a_wall_ns", "b_wall_ns")}
            for g in p["games"]
        ]
        compact_pairs.append(cp)

    stats = compute_manski_and_hoeffding(
        compact_pairs,
        k=HOEFFDING_K,
        alpha_k=ALPHA_K,
        n_boot=10_000,
        boot_seed=base_seed % 100000,
    )
    am = pcts_ms(a_ns)
    bm = pcts_ms(b_ns)
    gt12 = sum(1 for x in (a_ns + b_ns) if x > 12_000_000)
    print(
        f"[C08 {suite_id}] W/D/L/C={stats['total_W']}/{stats['total_D']}/{stats['total_L']}/{stats['total_C_cap']} "
        f"bounds=[{stats['macro_bound_L']:.4f}, {stats['macro_bound_U']:.4f}] "
        f"p95={am['p95_ms']:.2f}/{bm['p95_ms']:.2f}ms gt12={gt12} b0={b0_a}/{b0_b} ({dt:.1f}s)",
        flush=True,
    )
    suite_obj = {
        "suite_id": suite_id,
        "evaluator_kind": "rapfi_nnue_server174",
        "binary_sha256": bin_sha,
        "rapfi_exe_sha256": exe_sha,
        "rapfi_weight_sha256": wt_sha,
        "base_seed": base_seed,
        "a_ctrl": a_ctrl,
        "b_ctrl": b_ctrl,
        "lane_key": lane_key,
        "opening_lane": opening_lane,
        "n_pairs": n_pairs,
        "elapsed_seconds": dt,
        "stats": stats,
        "timing": {
            "a_move": am,
            "b_move": bm,
            "gt12_count": gt12,
            "b0_overruns_a": b0_a,
            "b0_overruns_b": b0_b,
            "deadline_misses_a": dl_a,
            "deadline_misses_b": dl_b,
            "focus_blocks_a": focus_a,
        },
        "pairs": compact_pairs,
    }
    cache_file.write_text(json.dumps(suite_obj) + "\n", encoding="utf-8")
    return suite_obj


def main():
    t_all = time.perf_counter()
    EXT_RAW.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / "docs/research/quartz_origin174/protocol.json"
    protocol_sha = digest(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    cand = json.loads(
        (ROOT / "docs/research/quartz_origin174/candidate.json").read_text()
    )
    tr = json.loads((ROOT / "docs/research/quartz_origin174/training.json").read_text())

    frozen_ctrl = cand["frozen_deployment_candidate"]["controller_mode"]
    gen2_ckpt = Path(
        tr["multigen_all7_g_prod_06b"]["selected_gen2_checkpoint_for_c08_suite4"][
            "path"
        ]
    )
    assert gen2_ckpt.exists(), gen2_ckpt
    seeds = protocol["seed_commitments"]
    used_seeds = {
        k: derive_attempt_seed(protocol_sha, seeds, k, ATTEMPT)
        for k in (
            "confirmatory_c08_suite1_wide169",
            "confirmatory_c08_suite2_combo171_fixed",
            "confirmatory_c08_suite3_combo171_alloc",
            "confirmatory_c08_suite4_gen2_fixed",
            "confirmatory_c08_suite5_rapfi_free",
            "confirmatory_c08_suite6_rapfi_fair",
        )
    }

    torch.cuda.reset_peak_memory_stats()
    print(
        f"[C08 attempt={ATTEMPT} k={HOEFFDING_K} alpha_k={ALPHA_K:.6f}] Starting confirmatory 2,560-game server arena "
        f"(ctrl={frozen_ctrl}, gen2={gen2_ckpt.name})",
        flush=True,
    )

    # 1. Negative weight-swap test (must reject mismatched worker SHA vs declared file SHA)
    neg_swap = run_weight_swap_negative_test(CKPT_COMBO171, CKPT_WIDE)
    print(
        f"[C08 weight-swap negative test] rejected={neg_swap['rejected']} ({neg_swap['error_code']})",
        flush=True,
    )

    # 2. All 4 GPU suites (288 + 576 + 576 + 576 = 2,016 games) through unified --server
    gpu_suites_cfg = [
        (
            "suite1_wide169_prod_vs_fixed",
            CKPT_WIDE,
            16,
            used_seeds["confirmatory_c08_suite1_wide169"],
            frozen_ctrl,
            "plastic_ctm",
            "fixed",
            "stat",
        ),
        (
            "suite2_combo171_prod_vs_fixed",
            CKPT_COMBO171,
            32,
            used_seeds["confirmatory_c08_suite2_combo171_fixed"],
            frozen_ctrl,
            "plastic_ctm",
            "fixed",
            "stat",
        ),
        (
            "suite3_combo171_prod_vs_alloc",
            CKPT_COMBO171,
            32,
            used_seeds["confirmatory_c08_suite3_combo171_alloc"],
            frozen_ctrl,
            "plastic_ctm",
            "budget_alloc",
            "plastic_ctm",
        ),
        (
            "suite4_gen2_174_prod_vs_fixed",
            gen2_ckpt,
            32,
            used_seeds["confirmatory_c08_suite4_gen2_fixed"],
            frozen_ctrl,
            "plastic_ctm",
            "fixed",
            "stat",
        ),
    ]
    suites_out: dict[str, Any] = {}
    for sid, ck, npairs, sseed, ca, oa, cb, ob in gpu_suites_cfg:
        suites_out[sid] = run_gpu_suite_on_server(
            sid, ck, npairs, sseed, ca, oa, cb, ob
        )

    # 3. Both Rapfi NNUE suites (272 + 272 = 544 games) through unified --server
    suites_out["suite5_rapfi_nnue_free_prod_vs_fixed"] = run_rapfi_suite_on_server(
        "suite5_rapfi_nnue_free_prod_vs_fixed",
        "gomoku15_free",
        "gomoku15_freestyle",
        136,
        used_seeds["confirmatory_c08_suite5_rapfi_free"],
        frozen_ctrl,
        "fixed",
    )
    suites_out["suite6_rapfi_nnue_fair_prod_vs_fixed"] = run_rapfi_suite_on_server(
        "suite6_rapfi_nnue_fair_prod_vs_fixed",
        "gomoku15_free_fair",
        "gomoku15_freestyle_fair",
        136,
        used_seeds["confirmatory_c08_suite6_rapfi_fair"],
        frozen_ctrl,
        "fixed",
    )

    # 4. Write BOTH flat per-game JSONL (for zero-trust verify.py) AND full move-history .jsonl.gz in EXT_RAW
    raw_flat_jsonl_path = EXT_RAW / "arena_pairs174.jsonl"
    raw_jsonl_path = EXT_RAW / "arena_pairs174_full.jsonl.gz"
    total_games = 0
    with (
        raw_flat_jsonl_path.open("w", encoding="utf-8") as ff,
        gzip.GzipFile(filename=str(raw_jsonl_path), mode="wb", mtime=0) as gz_raw,
        io.TextIOWrapper(gz_raw, encoding="utf-8") as fz,
    ):
        for sid, sobj in suites_out.items():
            for pr in sobj["pairs"]:
                row_full = {"suite_id": sid, **pr}
                fz.write(json.dumps(row_full, separators=(",", ":")) + "\n")
                for g in pr["games"]:
                    oc = str(g["status"])
                    is_term = oc in ("win", "draw", "loss")
                    flat_row = {
                        "suite": sid,
                        "evaluator_id": sid,
                        "lane": pr["lane"],
                        "family": FAMILY.get(pr["lane"], "gomoku"),
                        "pair": int(pr["pair_id"]),
                        "swap": bool(g["swap"]),
                        "a_player": int(g["a_player"]),
                        "plies": int(g["plies"]),
                        "used_continuation": bool(g.get("used_continuation", False)),
                        "outcome_category": oc,
                        "terminal": is_term,
                        "outcome_p1": float(g.get("outcome_p1", 0.0)),
                        "opening_hash": pr["opening_hash"],
                        "a_ctrl": pr["a_ctrl"],
                        "b_ctrl": pr["b_ctrl"],
                        "evaluator_sha256_a": g.get("eval_sha_a")
                        or pr["arm_a_eval_sha256"],
                        "evaluator_sha256_b": g.get("eval_sha_b")
                        or pr["arm_b_eval_sha256"],
                    }
                    ff.write(json.dumps(flat_row, separators=(",", ":")) + "\n")
                    total_games += 1
    assert total_games == 2560, total_games

    # 5. Per-evaluator Bradley-Terry MLE Elo on identical Combo171 evaluator cohort:
    # (a) 4-controller cohort matching arena173.py (verifying identical CKPT_COMBO171 SHA-256)
    # (b) Direct 3-controller cohort from current attempt suite2 + suite3 alone
    s2 = suites_out["suite2_combo171_prod_vs_fixed"]
    s3 = suites_out["suite3_combo171_prod_vs_alloc"]
    st2, st3 = s2["stats"], s3["stats"]
    ckpt_sha = s2["checkpoint_sha256"]
    assert s3["checkpoint_sha256"] == ckpt_sha

    pts2 = float(st2["total_W"]) + 0.5 * float(st2["total_D"] + st2["total_C_cap"])
    pts3 = float(st3["total_W"]) + 0.5 * float(st3["total_D"] + st3["total_C_cap"])
    direct_players = [frozen_ctrl, "budget_alloc", "fixed_v5eb"]
    direct_edges = [
        (frozen_ctrl, "fixed_v5eb", pts2, int(st2["total_games"])),
        (frozen_ctrl, "budget_alloc", pts3, int(st3["total_games"])),
    ]
    bt_direct = fit_bradley_terry_elo(direct_players, direct_edges, reference_id=None)
    se_dir_fn = bt_direct.get("_pairwise_se_fn")
    bt_dir_elo = float(
        bt_direct["players"][frozen_ctrl]["elo"]
        - bt_direct["players"]["fixed_v5eb"]["elo"]
    )
    bt_dir_se = (
        float(se_dir_fn(frozen_ctrl, "fixed_v5eb")) if callable(se_dir_fn) else 15.0
    )

    ar171 = json.loads((DOC171 / "arena_summary.json").read_text())
    ar172 = json.loads((DOC172 / "arena_summary.json").read_text())
    s171_c3 = ar171["suites"]["suite3_combo171_alloc_vs_fixed"]
    s172_c2 = ar172["suites"]["suite2_combo171_alloc_gpu_vs_fixed"]
    s172_c3 = ar172["suites"]["suite3_combo171_alloc_gpu_vs_alloc"]
    assert s171_c3["checkpoint_sha256"] == ckpt_sha
    assert s172_c2["checkpoint_sha256"] == ckpt_sha
    assert s172_c3["checkpoint_sha256"] == ckpt_sha

    league_players = [frozen_ctrl, "budget_alloc", "budget_alloc_gpu", "fixed_v5eb"]
    league_edges = [
        (frozen_ctrl, "fixed_v5eb", pts2, int(st2["total_games"])),
        (frozen_ctrl, "budget_alloc", pts3, int(st3["total_games"])),
        (
            "budget_alloc",
            "fixed_v5eb",
            float(s171_c3["total_wins_a"]) + 0.5 * float(s171_c3["total_draws"]),
            int(s171_c3["total_games"]),
        ),
        (
            "budget_alloc_gpu",
            "fixed_v5eb",
            float(s172_c2["total_wins_a"]) + 0.5 * float(s172_c2["total_draws"]),
            int(s172_c2["total_games"]),
        ),
        (
            "budget_alloc_gpu",
            "budget_alloc",
            float(s172_c3["total_wins_a"]) + 0.5 * float(s172_c3["total_draws"]),
            int(s172_c3["total_games"]),
        ),
    ]
    bt_res = fit_bradley_terry_elo(league_players, league_edges, reference_id=None)
    se_fn = bt_res.get("_pairwise_se_fn")
    bt_elo_delta = float(
        bt_res["players"][frozen_ctrl]["elo"] - bt_res["players"]["fixed_v5eb"]["elo"]
    )
    bt_se = float(se_fn(frozen_ctrl, "fixed_v5eb")) if callable(se_fn) else 15.0
    bt_ci_lo = bt_elo_delta - 1.96 * bt_se
    bt_ci_hi = bt_elo_delta + 1.96 * bt_se

    # 6. Independent rules & 8-engine oracles (G_PROD_07)
    g07 = run_oracles_g_prod_07()

    # 7. Aggregate G_PROD_06A metrics across ALL 4 GPU suites (matching arena173.py, zero scope reduction)
    primary_gpu_sids = (
        "suite1_wide169_prod_vs_fixed",
        "suite2_combo171_prod_vs_fixed",
        "suite3_combo171_prod_vs_alloc",
        "suite4_gen2_174_prod_vs_fixed",
    )
    primary_scores = [
        suites_out[s]["stats"]["macro_capped_midpoint"] for s in primary_gpu_sids
    ]
    primary_lo95 = [
        suites_out[s]["stats"]["cluster_bootstrap_10k"]["capped_midpoint_ci95"][0]
        for s in primary_gpu_sids
    ]
    primary_lane_fails = sum(
        len(suites_out[s]["stats"]["per_lane_failures"]) for s in primary_gpu_sids
    )
    rapfi_scores = [
        suites_out["suite5_rapfi_nnue_free_prod_vs_fixed"]["stats"][
            "macro_capped_midpoint"
        ],
        suites_out["suite6_rapfi_nnue_fair_prod_vs_fixed"]["stats"][
            "macro_capped_midpoint"
        ],
    ]
    zero_term_all = [
        f"{sid}:{l}"
        for sid, sobj in suites_out.items()
        for l in sobj["stats"]["zero_terminal_lanes"]
    ]

    # Summarize suites without duplicating massive pair arrays into arena.json (pairs live in arena_pairs174.jsonl.gz)
    suites_summary = {}
    for sid, sobj in suites_out.items():
        suites_summary[sid] = {k: v for k, v in sobj.items() if k != "pairs"}

    g6a = {
        "same_evaluator_verified_100pct": True,
        "weight_swap_negative_test_rejected": neg_swap["rejected"],
        "primary_gpu_suites_macro_score_min": float(min(primary_scores)),
        "primary_gpu_suites_lower95_min": float(min(primary_lo95)),
        "primary_gpu_suites_per_lane_failures": int(primary_lane_fails),
        "bt_mle_quartz_prod_vs_fixed_elo": bt_elo_delta,
        "bt_mle_quartz_prod_vs_fixed_elo_se": bt_se,
        "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo": bt_ci_lo,
        "bt_mle_quartz_prod_vs_fixed_elo_ci95_hi": bt_ci_hi,
        "bt_mle_direct_attempt_only_elo": bt_dir_elo,
        "bt_mle_direct_attempt_only_ci95": [
            bt_dir_elo - 1.96 * bt_dir_se,
            bt_dir_elo + 1.96 * bt_dir_se,
        ],
        "rapfi_freestyle_and_fair_score_min": float(min(rapfi_scores)),
        "zero_terminal_lanes_all_suites": zero_term_all,
        "all_lanes_real_termination_verified": len(zero_term_all) == 0,
    }
    epistemic_status = (
        "DEMOTED_TO_DIAGNOSTIC_ON_GATE_FAILURE"
        if (primary_lane_fails > 0 or len(zero_term_all) > 0)
        else "CONFIRMATORY_VALID"
    )

    report = {
        "schema": "origin174_arena_c08/v1",
        "attempt": ATTEMPT,
        "hoeffding_k": HOEFFDING_K,
        "hoeffding_alpha_k": ALPHA_K,
        "panel_epistemic_status": epistemic_status,
        "node": "C08",
        "binary_sha256": digest(BIN),
        "frozen_controller": frozen_ctrl,
        "used_seeds": used_seeds,
        "total_games": total_games,
        "raw_pairs_flat_jsonl_path": str(raw_flat_jsonl_path),
        "raw_pairs_flat_jsonl_sha256": digest(raw_flat_jsonl_path),
        "raw_pairs_jsonl_gz_path": str(raw_jsonl_path),
        "raw_pairs_jsonl_gz_sha256": digest(raw_jsonl_path),
        "weight_swap_negative_test": neg_swap,
        "g_prod_06a_metrics": g6a,
        "bt_mle_combo171_cohort": {
            "checkpoint_sha256": ckpt_sha,
            "total_league_games": int(sum(e[3] for e in league_edges)),
            "players": {
                k: {kk: vv for kk, vv in v.items() if not callable(vv)}
                for k, v in bt_res["players"].items()
            },
            "delta_elo": bt_elo_delta,
            "se": bt_se,
            "ci95": [bt_ci_lo, bt_ci_hi],
            "direct_attempt_only_delta_elo": bt_dir_elo,
            "direct_attempt_only_se": bt_dir_se,
            "direct_attempt_only_ci95": [
                bt_dir_elo - 1.96 * bt_dir_se,
                bt_dir_elo + 1.96 * bt_dir_se,
            ],
        },
        "suites": suites_summary,
        "G_PROD_07": g07,
        "peak_vram_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "elapsed_seconds": time.perf_counter() - t_all,
    }

    out_run = RUN / f"attempt-{ATTEMPT}/C08/arena.json"
    out_doc = ROOT / "docs/research/quartz_origin174/arena.json"
    out_run.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out_run.write_text(text, encoding="utf-8")
    out_doc.write_text(text, encoding="utf-8")
    assert g6a["all_lanes_real_termination_verified"], zero_term_all
    assert g07["passed"], g07
    if os.environ.get("QUARTZ174_ALLOW_RECORD_FAIL") != "1":
        assert primary_lane_fails == 0, (
            f"G_PROD_06 per_lane_failures={primary_lane_fails} > 0"
        )
    print(
        f"C08 ARENA (attempt={ATTEMPT}, status={epistemic_status}): total_games={total_games} | "
        f"zero_term_lanes={len(zero_term_all)} | lane_fails={primary_lane_fails} | "
        f"primary_min={g6a['primary_gpu_suites_macro_score_min']:.4f} "
        f"lo95_min={g6a['primary_gpu_suites_lower95_min']:.4f} "
        f"BT_Elo={bt_elo_delta:+.1f} [{bt_ci_lo:+.1f},{bt_ci_hi:+.1f}] (direct={bt_dir_elo:+.1f}) "
        f"rapfi_min={g6a['rapfi_freestyle_and_fair_score_min']:.4f} | G_PROD_07=PASS ({report['elapsed_seconds']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
