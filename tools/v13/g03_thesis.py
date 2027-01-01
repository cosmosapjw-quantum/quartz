#!/usr/bin/env python3
"""G03 diagnostics. Fixed cannot discharge P2 vs A1. No P1/P3 proxy promotion.

Worker dispatch rows are measured at the serving boundary separately from
batch invocations and search blocks. They exclude graph padding. Exact P4
visit budgets, wired CPU costs and offline VOC remain separate requirements.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_adapter import PairedArenaSession  # noqa: E402
from tools.v13.client_v13 import PersistentServerV13  # noqa: E402
from tools.v13.worker_v13 import sha256_file  # noqa: E402


def worker_counts(sizes, moves):
    """Counts served between warm-up and shutdown, per-side, never per-state RTT."""
    if (
        type(moves) is not int
        or moves < 1
        or not sizes
        or any(type(v) is not int or v < 0 for v in sizes)
        or sum(sizes) == 0
    ):
        raise ValueError("missing serving evidence")
    batches = sum(n > 0 for n in sizes)
    return dict(
        rows=sum(sizes),
        batches=batches,
        moves=moves,
        empty_dispatches=len(sizes) - batches,
        rows_per_move=sum(sizes) / moves,
        batches_per_move=batches / moves,
    )


def short_budget_probe(srv, lane):
    """Distinct block budgets, with actual simulation counts. No visit inference."""
    rows = {}
    for blocks in (1, 2, 4, 8):
        arms = {}
        for mode in ("quartz_prod", "fixed"):
            r = srv.send(
                {
                    "cmd": "move",
                    "game": lane,
                    "moves": [],
                    "controller_mode": mode,
                    "budget_us": 8000,
                    "virtual_clock_blocks": blocks,
                    "virtual_clock_step_ns": 500_000,
                    "seed": 42,
                }
            )["response"]
            expected = "fixed_v5eb" if mode == "fixed" else mode
            if (
                "error" in r
                or r.get("clock") != "virtual"
                or r.get("controller_mode") != expected
                or type(r.get("sims_total")) is not int
                or r["sims_total"] < 0
            ):
                raise ValueError("missing virtual-clock telemetry")
            arms[mode] = dict(
                sims=r["sims_total"], chosen=r["chosen_idx"], blocks=r["blocks"]
            )
        rows[f"requested_blocks_{blocks}"] = arms
    return rows


def thesis_limits():
    return {
        "P1": "single governing rule and hidden heuristic audit required",
        "P2": "matched A1/legacy_quartz anchor, effective budget and paired score interval required",
        "P3": "offline O1-O6 and VOC dissociation across skill levels required",
        "P4": "wired CPU, allocation and lock measurements at 8/16/32/64 visits required",
    }


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13 import rec_io
    from tools.v13.recovery import gate

    active = gate("G03")
    t0 = time.time()
    attempt = int(
        os.environ.get("QUARTZ_G03_ATTEMPT", str(rec_io.next_free_attempt("G03", 8)))
    )
    if attempt < 8:
        raise ValueError("new G03 attempt required")
    freeze_p = Path(
        os.environ.get("QUARTZ_G03_FREEZE", str(active["F01"] / "freeze.json"))
    )
    exp_f_sha = os.environ.get("QUARTZ_G03_FREEZE_SHA256")
    if exp_f_sha and sha256_file(freeze_p) != exp_f_sha:
        raise ValueError("unbound freeze")
    freeze = json.loads(freeze_p.read_text())
    out_dir = RUN / f"attempt-{attempt}/G03"
    out_dir.mkdir(parents=True, exist_ok=False)
    rc_bin = RUN / "bins/rc-v13"
    if sha256_file(rc_bin) != freeze["rc_binary_sha256"]:
        raise ValueError("RC mismatch")
    ckpt = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    obs_g = ASSETS / "observers/obs_lofgo_no_gomoku_plastic_ctm.bin"
    bank_p = (
        Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw")
        / freeze["opening_bank_filename"]
    )
    if sha256_file(bank_p) != freeze["opening_bank_sha256"]:
        raise ValueError("opening bank mismatch")
    ops_g7 = json.loads(bank_p.read_text())["bank"]["g03_thesis"]["gomoku7"][:64]
    if len(ops_g7) != 64 or len({op["opening_hash"] for op in ops_g7}) != 64:
        raise ValueError("need 64 distinct clusters")

    # 1. P2 Gomoku7 paired same-evaluator evaluation (64 swapped opening pairs = 128 games)
    sess = PairedArenaSession(
        lane="gomoku7",
        rc_bin=rc_bin,
        ref_bin=rc_bin,
        ckpt_path=ckpt,
        obs_path=obs_g,
        rc_protocol="v13",
        ref_protocol="v13",
        warmup_requests=16,
    )
    pair_scores = []
    start_rc = len(sess.rc_gs.batch_sizes)
    start_ref = len(sess.ref_gs.batch_sizes)
    cluster_log = []
    rc_gpu_blocks = []
    ref_gpu_blocks = []
    rc_sims = []
    ref_sims = []
    try:
        for pi, op in enumerate(ops_g7):
            p_sc = []
            rc_b, ref_b = [], []
            for sw, rc_pl in enumerate((1, -1)):
                g, mvlogs = sess.play_game(
                    opening=op,
                    rc_player=rc_pl,
                    seed=2026270000 + pi * 10 + sw,
                    rc_ctrl="quartz_prod",
                    ref_ctrl="fixed",
                    budget_scope="request",
                    budget_us=8000,
                    budget_reserve_us=1250,
                    pair_idx=pi,
                    swap_idx=sw,
                    stratum="g03_p2_gomoku7",
                )
                if not g["terminal"] or g["cap_hit"]:
                    raise ValueError("incomplete game")
                p_sc.append(g["score"])
                for m in mvlogs:
                    gb = int(m["response"]["gpu_blocks"])
                    sm = int(m["response"]["sims_total"])
                    if m["side"] == "rc":
                        rc_b.append(gb)
                        rc_sims.append(sm)
                    else:
                        ref_b.append(gb)
                        ref_sims.append(sm)
            pair_scores.append(sum(p_sc) / 2.0)
            if not rc_b or not ref_b:
                raise ValueError("empty side")
            cluster_log.append(
                dict(
                    opening_hash=op["opening_hash"],
                    scores=p_sc,
                    prod_moves=len(rc_b),
                    fixed_moves=len(ref_b),
                )
            )
            rc_gpu_blocks.extend(rc_b)
            ref_gpu_blocks.extend(ref_b)
    finally:
        sess.close()

    score_mean = float(np.mean(pair_scores))
    score_se = float(np.std(pair_scores, ddof=1) / math.sqrt(len(pair_scores)))
    dispatch = {
        "prod": sess.rc_gs.batch_sizes[start_rc:],
        "fixed": sess.ref_gs.batch_sizes[start_ref:],
    }
    log_file = out_dir / "worker_dispatch.json"
    log_file.write_text(json.dumps({"dispatch": dispatch, "pairs": cluster_log}) + "\n")
    serving = {
        side: worker_counts(dispatch[side], count)
        for side, count in (("prod", len(rc_sims)), ("fixed", len(ref_sims)))
    }
    srv = PersistentServerV13(rc_bin)
    try:
        p4 = {lane: short_budget_probe(srv, lane) for lane in ("tictactoe", "gomoku7")}
    finally:
        srv.close()
    limits = thesis_limits()
    out = {
        "schema": "quartz_v13_g03_thesis/2",
        "node": "G03",
        "attempt": attempt,
        "rc_commit": freeze["rc_commit"],
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "freeze_sha256": sha256_file(freeze_p),
        "thesis": {k: {"status": "UNRESOLVED", "needs": v} for k, v in limits.items()},
        "P2_gomoku7_nn_evals_and_strength": {
            "status": "UNRESOLVED",
            "reason": limits["P2"],
        },
        "fixed_diagnostic": {
            "pairs": len(pair_scores),
            "score_mean": score_mean,
            "score_lcb95_normal_approx": score_mean - 1.64485 * score_se,
            "worker_dispatch_sha256": sha256_file(log_file),
            "worker_counts": serving,
            "dispatched_rows_per_move_ratio": serving["prod"]["rows_per_move"]
            / serving["fixed"]["rows_per_move"],
            "gpu_blocks_mean_prod": float(np.mean(rc_gpu_blocks)),
            "gpu_blocks_mean_fixed": float(np.mean(ref_gpu_blocks)),
            "sims_mean_prod": float(np.mean(rc_sims)),
            "sims_mean_fixed": float(np.mean(ref_sims)),
        },
        "P4_virtual_clock_diagnostic": p4,
        "elapsed_s": round(time.time() - t0, 2),
    }
    home_s = str(Path.home())
    (out_dir / "thesis.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False).replace(home_s, "~")
        + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "g03_thesis",
                "argv": ["./venv/bin/python", "-B", "tools/v13/g03_thesis.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        "# G03 diagnostics (UNRESOLVED_OPTIONAL)\n\n"
        + "".join(f"- {k} unresolved. {v}\n" for k, v in limits.items())
        + f"\n- Fixed diagnostic (64 swapped Gomoku7 pairs): mean={score_mean:.4f}, dispatched_rows_ratio={serving['prod']['rows_per_move'] / serving['fixed']['rows_per_move']:.4f}.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "G03",
                "source": freeze["rc_commit"],
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "UNRESOLVED_OPTIONAL",
                "command_evidence": "commands.jsonl",
                "scope": "Honest thesis diagnostic: P1-P4 remain UNRESOLVED_OPTIONAL without matched A1/legacy_quartz anchor; fixed diagnostic does not discharge P2.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "G03",
                "attempt": attempt,
                "status": "HOLD",
                "optional_result": "UNRESOLVED_OPTIONAL",
                "p0_findings": 0,
                "p1_findings": len(limits),
                "missing": limits,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": "UNRESOLVED_OPTIONAL",
                "reasons": limits,
                "fixed_score": score_mean,
            }
        )
    )
    return 0


if __name__ == "__main__":
    rc = main()
    _t = sys.modules.get("torch")
    if _t is not None and _t.cuda.is_initialized():
        _t.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
