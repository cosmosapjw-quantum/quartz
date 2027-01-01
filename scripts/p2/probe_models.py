#!/usr/bin/env python3
"""Tactical-literacy probe of gomoku7 (7x7, k=4) checkpoints.

For positions sampled by uniform random play and classified exactly with the
terminal-semantics certificate (pure Python), report per checkpoint:
  win_top1 / win_mass   : policy top-1 hit / prior mass on an immediate win
  block_top1/block_mass : same on the unique non-losing move
  uniform_mass          : 1/|legal| baseline for comparison
Checkpoints are deduplicated by SHA-256.  Output: JSON lines to stdout.
"""

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/p2"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from audit_blocks import N, legal, safe_moves, wins  # noqa: E402
from quartz.encoders import GomokuEncoder  # noqa: E402
from quartz.models_torch import AlphaZeroNet  # noqa: E402
from quartz.training_catalog import GAME_CONFIGS  # noqa: E402

torch.set_num_threads(2)


def positions_from_games(path, n_each=200):
    """Certified positions that occurred in recorded p2bench games (fast path)."""
    wins_, blocks = [], []
    for line in open(path):
        g = json.loads(line)
        b = [0] * (N * N)
        p = 1
        plies = [int(x) for x in g["opening_id"].split("_")[1:]] + [
            m["best"] for m in g["moves"]
        ]
        for mv in plies:
            lg = legal(b)
            wm = [m for m in lg if wins(b, m, p)]
            if wm and len(wins_) < n_each:
                wins_.append((list(b), p, set(wm)))
            elif not wm and len(blocks) < n_each:
                sm = safe_moves(b, p)
                if len(sm) == 1:
                    blocks.append((list(b), p, set(sm)))
            b[mv] = p
            p = -p
        if len(wins_) >= n_each and len(blocks) >= n_each:
            break
    return wins_, blocks


def sample_positions(n_each=150, seed=7):
    rng = random.Random(seed)
    wins_, blocks = [], []
    while len(wins_) < n_each or len(blocks) < n_each:
        b = [0] * (N * N)
        p = 1
        for _ in range(rng.randrange(4, 30)):
            lg = legal(b)
            if not lg:
                break
            win_moves = [m for m in lg if wins(b, m, p)]
            if win_moves:
                if len(wins_) < n_each:
                    wins_.append((list(b), p, set(win_moves)))
                break
            sm = safe_moves(b, p)
            if len(sm) == 1 and len(blocks) < n_each:
                blocks.append((list(b), p, {sm[0]}))
                break
            if not sm:
                break
            b[rng.choice(sm)] = p
            p = -p
    return wins_, blocks


def load(path):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
    if not isinstance(state, dict):
        return None
    cfg = dict(GAME_CONFIGS["gomoku7"])
    meta = raw.get("cfg") or {} if isinstance(raw, dict) else {}
    for k in ("blocks", "filters", "vh", "ch", "board", "actions"):
        if k in meta:
            cfg[k] = meta[k]
    tower = {
        int(k.split(".")[1])
        for k in state
        if k.startswith("tower.") and k.split(".")[1].isdigit()
    }
    if tower and "blocks" not in meta:
        cfg["blocks"] = max(tower) + 1
    if (cfg["ch"], cfg["board"], cfg["actions"]) != (17, 7, 49):
        return None
    m = AlphaZeroNet(cfg)
    m.load_state_dict(state, strict=True)
    m.eval()
    return m


def score(model, items, enc):
    feats = np.stack(
        [
            np.asarray(enc.encode(np.array(b, dtype=np.int8), p), dtype=np.float32)
            for b, p, _ in items
        ]
    )
    with torch.inference_mode():
        logits, _v = model(torch.from_numpy(feats))
    top1 = mass = unif = 0.0
    for i, (b, p, good) in enumerate(items):
        lg = [j for j in range(N * N) if b[j] == 0]
        pr = torch.softmax(logits[i, lg], 0).numpy()
        best = lg[int(np.argmax(pr))]
        top1 += best in good
        mass += float(sum(pr[lg.index(g)] for g in good))
        unif += len(good) / len(lg)
    k = len(items)
    return top1 / k, mass / k, unif / k


class EngineRootEncoder:
    """Encoding the Rust engine feeds at a search_nn root (no history in the
    request: every stone in all 8 history planes); EXIT1 is trained on it."""

    def encode(self, board, player):
        from exit_train import encode_engine_nohistory

        return encode_engine_nohistory(board, player).reshape(17, N, N)


def main():
    engine_enc = "--engine-encoding" in sys.argv
    argv = [a for a in sys.argv if a != "--engine-encoding"]
    paths = [line.strip() for line in open(argv[1]) if line.strip()]
    enc = EngineRootEncoder() if engine_enc else GomokuEncoder(7, 4)
    wpos, bpos = positions_from_games(argv[2]) if len(argv) > 2 else sample_positions()
    seen = set()
    for path in paths:
        try:
            h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except Exception:
            continue
        if h in seen:
            continue
        seen.add(h)
        try:
            model = load(path)
        except Exception as exc:  # incompatible checkpoint
            print(json.dumps({"path": path, "error": type(exc).__name__}), flush=True)
            continue
        if model is None:
            continue
        w = score(model, wpos, enc)
        b = score(model, bpos, enc)
        print(
            json.dumps(
                {
                    "path": path,
                    "sha": h[:16],
                    "win_top1": round(w[0], 3),
                    "win_mass": round(w[1], 3),
                    "win_uniform": round(w[2], 3),
                    "block_top1": round(b[0], 3),
                    "block_mass": round(b[1], 3),
                    "block_uniform": round(b[2], 3),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
