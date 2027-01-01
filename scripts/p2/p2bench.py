#!/usr/bin/env python3
"""P2 benchmark runner (QUARTZ P2 rebuild, 2026-12-01).

Paired, colour-swapped games between two search arms that share one NN7
checkpoint, played through the ORIGINAL runtime: Python ``NNSearchClient``
(torch evaluator) <-> Rust ``mcts_demo`` ``search_nn`` server.  Every arm is
derived from the A1_legacy_base configuration built by
``scripts/controller_sweep.py`` (``build_base_cfg`` -> ``build_anchor_candidates``
-> ``apply_runtime_overrides``), so A1 here is the historical anchor, not a
relabelled bridge.

Cost receipts per move: engine ``evaluator_calls`` (logical NN requests),
physical NN rows (forward-pre-hook on the torch module; the process-wide
Python NN cache is disabled so cross-game reuse cannot leak into the metric),
wall time, Rust-server CPU time and Python CPU time.

Openings: all 2-ply openings (black a, white b) deduplicated under the eight
board symmetries (D4); black to move.  Split by a SHA-256 of the canonical
position: ``dev`` (hash % 3 == 0) for exploration/calibration, ``confirm``
otherwise.  The split is a pure function of the position.

Arm grammar: ``BASE[_k<kappa>][_m<min>][_t1]@<iters>`` with BASE in ARM_BASES.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QUARTZ_NO_COMPILE", "1")
os.environ.setdefault("QUARTZ_DISABLE_NN_CACHE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

N = 7
WIN = 4
# Set by --record-policy (propagated to spawn workers via the environment).
RECORD_POLICY = os.environ.get("P2_RECORD_POLICY") == "1"

MODELS = {
    "41": (
        "/home/cosmosapjw/Dropbox/personal_projects/quartz_kinetic46_confirm_backups/models/seed_41_gen2.pt",
        "d058771b43e948a9dec121be72bc0aa4228b2bdd9d1b52e55ccdc36626ca471b",
    ),
    "101": (
        "/home/cosmosapjw/Dropbox/personal_projects/quartz/results/phase15_stage7/gomoku7/training/seed_101/best.pt",
        "887b8b9d1861857824e1aec6ca46eb8c89551c7ea3af2774becdd905d661d211",
    ),
    "211": (
        "/home/cosmosapjw/Dropbox/personal_projects/quartz/results/phase8c_v4_kl_lucb_stop/gomoku7/models/T1_noS_noVL/seed_11/latest.pt",
        "6363a1205555df223970771e63fd87846b41172e8403e1a38e3983a989839dbb",
    ),
}

# Additional evaluators (not the locked NN7 bank), registered as name=path on
# the command line and propagated to spawn workers through the environment.
for _name, (_path, _sha) in json.loads(os.environ.get("P2_EXTRA_MODELS", "{}")).items():
    MODELS[_name] = (_path, _sha)

# Overrides applied on top of the A1_legacy_base cfg.
ARM_BASES = {
    "A1": {},  # historical anchor (VOC halt, 4 threads, batch 8)
    "FIX": {"halt_mode": "fixed"},  # same shaping, no adaptive halt
    "PUCT": {"search_profile": "baseline"},  # plain PUCT, VL off, fixed iterations
    "SH": {"meta_cert": 8},  # A1 behaviour + shadow certificate/lock telemetry
    "C": {"meta_cert": 1},  # exact 2-ply certificate (win/block/lost)
    "C3": {"meta_cert": 3},  # + exact 3-ply win certificate
    "L": {"meta_cert": 4},  # exact budget lock only
    "CL": {"meta_cert": 5},  # certificate + lock
    "C3L": {"meta_cert": 7},  # certificate + win3 + lock
    "I": {"meta_cert": 16},  # decided-leaf certificates inside the tree
    "C3I": {"meta_cert": 19},  # root certificates + internal certificates
    "C3LI": {"meta_cert": 23},  # root certificates + lock + internal certificates
    "F2": {"meta_cert": 55},
    "F3": {"meta_cert": 87},
    "F5": {"meta_cert": 151},
    "M5": {"meta_cert": 279},
    "D5": {"meta_cert": 535},
    "E5": {"meta_cert": 1047},
    "R5": {"meta_cert": 2071},
    "S5": {"meta_cert": 4119},
    "B5": {"meta_cert": 8215},
    "T5": {"meta_cert": 16407},
    "A1V": {"meta_cert": 32768},
    "B5V": {"meta_cert": 40983},
    "B5Q": {"meta_cert": 73751},
    "B5J": {"meta_cert": 139287},
    "B5K": {"meta_cert": 270359},
    "B5H": {"meta_cert": 532503},
    "F0": {"meta_cert": 7381015},
    "F1": {"meta_cert": 3186711},
    "N0": {"meta_cert": 5283863},
    "N1": {"meta_cert": 1089559},
    "PF": {"meta_cert": 11575319},
    "PN": {"meta_cert": 9478167},
    "P116": {"meta_cert": 19963927},
    "C116": {"meta_cert": 19963927},
    "F116": {"meta_cert": 154181655},
    "A116": {"meta_cert": 288399383},
    "R116": {"meta_cert": 53518359},
    "U116": {"meta_cert": 120627223},
    "P117": {"meta_cert": 540057623},
    "C117": {"meta_cert": 540057623},
    "F117": {"meta_cert": 674275351},
    "B117": {"meta_cert": 573612055},
    "A117": {"meta_cert": 808493079},
    "V118": {"meta_cert": 1647353879},
    "R118": {"meta_cert": 1748017175},
    "X118": {"meta_cert": 1882234903},
    "G119": {"meta_cert": 1781571607},
    "D119": {"meta_cert": 1915789335},
    "J119": {"meta_cert": 2016452631},
    "N120": {"meta_cert": 1680908311},
    "T120": {"meta_cert": 1714462743},
    "A120": {"meta_cert": 1815126039},
    "K121": {"meta_cert": 1982898199},
    "C121": {"meta_cert": 1949343767},
    "H121": {"meta_cert": 2083561495},
    "U123": {"meta_cert": 2955976727},
    "J123": {"meta_cert": 2989531159},
    "P123": {"meta_cert": 3023085591},
    "Q123": {"meta_cert": 3056640023},
    "B123": {"meta_cert": 3090194455},
    "H123": {"meta_cert": 3123748887},
    "W124": {"meta_cert": 3761283095},
    "K124": {"meta_cert": 3794837527},
    "I124": {"meta_cert": 3828391959},
    "E125": {"meta_cert": 3861946391},
    "F125": {"meta_cert": 3895500823},
    "H125": {"meta_cert": 3929055255},
    "S122": {"meta_cert": 2687541271},
    "L122": {"meta_cert": 2721095703},
    "R122": {"meta_cert": 2754650135},
    "V122": {"meta_cert": 2788204567},
    "F122": {"meta_cert": 2821758999},
    "D122": {"meta_cert": 2855313431},
    "E122": {"meta_cert": 2888867863},
    "G122": {"meta_cert": 2922422295},
}

# Rust server binary; P2_RUST_BINARY lets a second build (separate target dir)
# run while experiments on the main build are still in progress.
RUST_BINARY = os.environ.get("P2_RUST_BINARY", str(ROOT / "target/release/mcts_demo"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- openings
def _transforms():
    out = []
    for k in range(4):
        for flip in (False, True):

            def t(i, k=k, flip=flip):
                r, c = divmod(i, N)
                if flip:
                    c = N - 1 - c
                for _ in range(k):
                    r, c = c, N - 1 - r
                return r * N + c

            out.append(t)
    return out


TRANSFORMS = _transforms()


def canonical(black, white):
    forms = []
    for t in TRANSFORMS:
        forms.append(
            (tuple(sorted(t(i) for i in black)), tuple(sorted(t(i) for i in white)))
        )
    return min(forms)


def opening_bank():
    seen = {}
    for a in range(N * N):
        for b in range(N * N):
            if a == b:
                continue
            key = canonical([a], [b])
            if key not in seen:
                seen[key] = [key[0][0], key[1][0]]
    rows = []
    for key in sorted(seen):
        moves = seen[key]
        h = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        rows.append(
            {
                "opening_id": f"O2_{moves[0]:02d}_{moves[1]:02d}",
                "moves": moves,
                "sha": h[:16],
                "split": "dev" if int(h, 16) % 3 == 0 else "confirm",
            }
        )
    return rows


# ---------------------------------------------------------------- arms
def parse_arm(spec: str):
    name, iters = spec.split("@")
    parts = name.split("_")
    base = parts[0]
    over = dict(ARM_BASES[base])
    for p in parts[1:]:
        if p.startswith("k"):
            over["meta_kappa"] = float(p[1:])
        elif p.startswith("m"):
            over["meta_kappa_min"] = int(p[1:])
        elif p == "t1":
            over.update({"n_threads": 1, "batch_size": 1, "batch_timeout_us": 0})
        else:
            raise ValueError(f"bad arm token {p!r} in {spec!r}")
    return base, int(iters), over


def arm_cfg(spec: str, model_path: str):
    import controller_sweep as cs
    from quartz.eval_runtime_profile import load_eval_runtime_overrides_from_model

    _base, iters, over = parse_arm(spec)
    base_cfg, device = cs.build_base_cfg("gomoku7", "cpu", iters_override=iters)
    cand = [
        c for c in cs.build_anchor_candidates(base_cfg) if c["id"] == "A1_legacy_base"
    ][0]
    cfg = cs.apply_runtime_overrides(base_cfg, cand["overrides"])
    cfg.update(load_eval_runtime_overrides_from_model(model_path, str(device)))
    cfg["iters"] = int(iters)
    cfg.update(over)
    return cfg, device


# ---------------------------------------------------------------- game
def winner_after(board, mv, player):
    r0, c0 = divmod(mv, N)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for sgn in (1, -1):
            r, c = r0 + sgn * dr, c0 + sgn * dc
            while 0 <= r < N and 0 <= c < N and board[r * N + c] == player:
                cnt += 1
                r += sgn * dr
                c += sgn * dc
        if cnt >= WIN:
            return True
    return False


class Side:
    def __init__(self, spec, model_id):
        import psutil
        import controller_sweep as cs
        from quartz import runtime_support as support_mod

        path, _want = MODELS[model_id]
        self.spec = spec
        self.cfg, device = arm_cfg(spec, path)
        self.manifest_hash = support_mod.search_manifest_hash(self.cfg)
        self.client = cs._new_search_client(path, self.cfg, device, RUST_BINARY)
        self.rows = 0
        self.batches = 0
        self.restarts = 0

        def hook(_m, x):
            self.rows += int(x[0].shape[0])
            self.batches += 1

        self.client.model.register_forward_pre_hook(hook)
        self.proc = psutil.Process(self.client.proc.pid)

    def server_cpu(self):
        # NNSearchClient restarts the Rust server after a stalled search
        # (QUARTZ_SEARCH_STALL_TIMEOUT_S); follow the new pid and record it.
        import psutil

        try:
            if self.client.proc is not None and self.proc.pid != self.client.proc.pid:
                self.proc = psutil.Process(self.client.proc.pid)
                self.restarts += 1
            t = self.proc.cpu_times()
            return t.user + t.system
        except psutil.NoSuchProcess:
            self.restarts += 1
            if self.client.proc is not None:
                self.proc = psutil.Process(self.client.proc.pid)
            return 0.0

    def move(self, board, player, state_meta=None):
        r0, b0, k0 = self.rows, self.batches, self.restarts
        s0 = self.server_cpu()
        p0 = time.process_time()
        t0 = time.perf_counter()
        res = self.client.search_move(
            board,
            player,
            self.cfg.get("penalty_mode", "GatedRefresh"),
            state_meta=state_meta,
        )
        wall = time.perf_counter() - t0
        rb = res.get("realized_budget") or {}
        rec = {
            "best": int(res.get("best_move", -1)),
            "it": res.get("iterations"),
            "ec": rb.get("evaluator_calls", res.get("evaluator_calls")),
            "rows": self.rows - r0,
            "nb": self.batches - b0,
            "stop": res.get("stop_reason"),
            "v": res.get("value"),
            "wall_ms": round(wall * 1e3, 3),
            "srv_cpu_ms": round((self.server_cpu() - s0) * 1e3, 3),
            "py_cpu_ms": round((time.process_time() - p0) * 1e3, 3),
        }
        if self.restarts != k0 or wall > 60.0:
            # Censoring record: the search stalled and the server was restarted
            # (rows include the abandoned attempt; ec covers the retry only).
            rec["server_restart"] = True
        meta = rb.get("meta") or res.get("meta")
        if meta:
            rec["meta"] = meta
        if RECORD_POLICY:
            rec["pi"] = [
                [int(e[0]), round(float(e[1]), 5)] for e in (res.get("policy") or [])
            ]
        return rec

    def close(self):
        try:
            self.client.stop()
        except Exception:
            pass


def play(sides, opening, x_black, max_plies=N * N):
    import numpy as np

    board = np.zeros(N * N, dtype=np.int8)
    player = 1
    for m in opening["moves"]:
        board[m] = player
        player = -player
    moves = []
    winner = 0
    while len(moves) + len(opening["moves"]) < max_plies:
        side = "X" if ((player == 1) == x_black) else "Y"
        rec = sides[side].move(board, player)
        rec["side"] = side
        mv = rec["best"]
        if mv < 0 or mv >= N * N or board[mv] != 0:
            rec["illegal"] = True
            moves.append(rec)
            winner = -player  # illegal move forfeits (recorded, never silently skipped)
            break
        board[mv] = player
        moves.append(rec)
        if winner_after(board, mv, player):
            winner = player
            break
        if not (board == 0).any():
            break
        player = -player
    if winner == 0:
        x_score = 0.5
    else:
        x_score = 1.0 if ((winner == 1) == x_black) else 0.0
    return x_score, moves


def run_block(block):
    """One worker task: fixed (model, X arm, Y arm), many (opening, colour) games."""
    import torch

    torch.set_num_threads(1)
    model_id, x_spec, y_spec, games = block
    sides = {"X": Side(x_spec, model_id), "Y": Side(y_spec, model_id)}
    out = []
    try:
        for opening, x_black in games:
            t0 = time.time()
            x_score, moves = play(sides, opening, x_black)
            agg = {}
            for side in ("X", "Y"):
                ms = [m for m in moves if m["side"] == side]
                agg[side] = {
                    "moves": len(ms),
                    "ec": sum(int(m["ec"] or 0) for m in ms),
                    "rows": sum(int(m["rows"]) for m in ms),
                    "wall_ms": round(sum(m["wall_ms"] for m in ms), 3),
                    "srv_cpu_ms": round(sum(m["srv_cpu_ms"] for m in ms), 3),
                    "py_cpu_ms": round(sum(m["py_cpu_ms"] for m in ms), 3),
                }
            out.append(
                {
                    "model": model_id,
                    "x": x_spec,
                    "y": y_spec,
                    "x_manifest": sides["X"].manifest_hash,
                    "y_manifest": sides["Y"].manifest_hash,
                    "opening_id": opening["opening_id"],
                    "split": opening["split"],
                    "x_black": bool(x_black),
                    "x_score": x_score,
                    "plies": len(moves),
                    "agg": agg,
                    "moves": moves,
                    "t": round(time.time() - t0, 3),
                }
            )
    finally:
        for s in sides.values():
            s.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", help="X arm spec, e.g. C3L@64")
    ap.add_argument("--y", help="Y arm spec, e.g. A1@64")
    ap.add_argument("--models", default="101")
    ap.add_argument("--split", default="dev", choices=["dev", "confirm", "all"])
    ap.add_argument(
        "--limit", type=int, default=0, help="max openings (0 = all in split)"
    )
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--block", type=int, default=8, help="openings per worker task")
    ap.add_argument("--out")
    ap.add_argument("--dump-openings", action="store_true")
    ap.add_argument(
        "--record-policy",
        action="store_true",
        help="store the root visit policy per move (training data)",
    )
    ap.add_argument(
        "--openings-file",
        default=None,
        help="JSON with an 'openings' list (e.g. heldout_openings.py output); "
        "replaces the 2-ply bank and the --split filter",
    )
    args = ap.parse_args()
    if args.record_policy:
        os.environ["P2_RECORD_POLICY"] = "1"

    bank = opening_bank()
    if args.openings_file:
        bank = json.loads(Path(args.openings_file).read_text())["openings"]
    if args.dump_openings:
        print(
            json.dumps(
                {
                    "n": len(bank),
                    "dev": sum(o["split"] == "dev" for o in bank),
                    "openings": bank,
                }
            )
        )
        return
    if args.openings_file:
        sel = list(bank)
    else:
        sel = [o for o in bank if args.split == "all" or o["split"] == args.split]
    sel = sel[args.offset :]
    if args.limit:
        sel = sel[: args.limit]
    models = []
    extra = json.loads(os.environ.get("P2_EXTRA_MODELS", "{}"))
    for spec in [m for m in args.models.split(",") if m]:
        if "=" in spec:
            name, path = spec.split("=", 1)
            extra[name] = (path, sha256_file(path))
            MODELS[name] = extra[name]
            spec = name
        models.append(spec)
    os.environ["P2_EXTRA_MODELS"] = json.dumps(extra)
    for m in models:
        got = sha256_file(MODELS[m][0])
        assert got == MODELS[m][1], (m, got)
    blocks = []
    for m in models:
        for i in range(0, len(sel), args.block):
            chunk = sel[i : i + args.block]
            games = [(o, xb) for o in chunk for xb in (True, False)]
            blocks.append((m, args.x, args.y, games))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "x": args.x,
        "y": args.y,
        "models": models,
        "split": "file" if args.openings_file else args.split,
        "openings_file": args.openings_file,
        "openings_file_sha256": sha256_file(args.openings_file)
        if args.openings_file
        else None,
        "n_openings": len(sel),
        "first": sel[0]["opening_id"] if sel else None,
        "argv": sys.argv,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "nn_cache_disabled": os.environ.get("QUARTZ_DISABLE_NN_CACHE"),
        "models_resolved": {
            m: {"path": MODELS[m][0], "sha256": MODELS[m][1]} for m in models
        },
        "binary": RUST_BINARY,
        "binary_sha256": sha256_file(RUST_BINARY),
    }
    with open(out.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    n = 0
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool, open(out, "a") as f:
        for rows in pool.imap_unordered(run_block, blocks):
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            f.flush()
            n += len(rows)
            print(f"[{time.time() - t0:7.1f}s] games={n}", flush=True)


if __name__ == "__main__":
    main()
