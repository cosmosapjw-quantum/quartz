#!/usr/bin/env python3
"""Input-encoding probe: training-time history encoding vs inference encodings.

Training (quartz.selfplay_runtime.encode_board_with_history) feeds 8 history
steps (planes 2t, 2t+1 = board t plies ago; zeros before the game start).
The search_nn request path sends only the current board; the Rust encoder
then puts every stone in all 8 history planes.  quartz.encoders.GomokuEncoder
(used by several Origin research engines) fills only t=0.

For every must-block / immediate-win position that occurred in recorded
games, compare the NN prior mass on the certified move under the three
encodings.  Pure diagnostic; no engine involved.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/p2"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import p2bench  # noqa: E402
from audit_blocks import legal, safe_moves, wins  # noqa: E402
from quartz.selfplay_runtime import encode_board_with_history  # noqa: E402

torch.set_num_threads(2)


def rust_style(board, player):
    enc = np.zeros((17, 7, 7), dtype=np.float32)
    a = np.asarray(board).reshape(7, 7)
    for t in range(8):
        enc[2 * t] = a == player
        enc[2 * t + 1] = (a != 0) & (a != player)
    if player == 1:
        enc[16] = 1.0
    return enc


def t0_only(board, player):
    enc = np.zeros((17, 7, 7), dtype=np.float32)
    a = np.asarray(board).reshape(7, 7)
    enc[0] = a == player
    enc[1] = (a != 0) & (a != player)
    if player == 1:
        enc[16] = 1.0
    return enc


def main():
    path_games, model_id = sys.argv[1], sys.argv[2]
    cfg = {"board": 7}
    side = p2bench.Side("A1@64", model_id)
    model = side.client.model
    items = []
    for line in open(path_games):
        g = json.loads(line)
        b = [0] * 49
        p = 1
        seq12 = []
        opening = [int(x) for x in g["opening_id"].split("_")[1:]]
        plies = opening + [m["best"] for m in g["moves"]]
        for mv in plies:
            seq12.append([1 if v == 1 else 2 if v == -1 else 0 for v in b])
            lg = legal(b)
            win_moves = [m for m in lg if wins(b, m, p)]
            kind, good = None, None
            if win_moves:
                kind, good = "win", set(win_moves)
            else:
                sm = safe_moves(b, p)
                if len(sm) == 1:
                    kind, good = "block", set(sm)
            if kind:
                items.append((kind, list(b), p, list(seq12), good))
            b[mv] = p
            p = -p
        if len(items) > 400:
            break
    res = {}
    for name in ("history", "rust_all_planes", "t0_only"):
        feats = []
        for kind, b, p, seq, good in items:
            if name == "history":
                feats.append(
                    encode_board_with_history(
                        cfg, seq, len(seq) - 1, 1 if p == 1 else 2
                    )
                )
            elif name == "rust_all_planes":
                feats.append(rust_style(b, p))
            else:
                feats.append(t0_only(b, p))
        with torch.inference_mode():
            logits, _ = model(torch.from_numpy(np.stack(feats).astype(np.float32)))
        agg = {}
        for i, (kind, b, p, seq, good) in enumerate(items):
            lg = [j for j in range(49) if b[j] == 0]
            pr = torch.softmax(logits[i, lg], 0).numpy()
            top = lg[int(np.argmax(pr))]
            a = agg.setdefault(kind, [0, 0.0, 0.0, 0])
            a[0] += int(top in good)
            a[1] += float(sum(pr[lg.index(x)] for x in good))
            a[2] += len(good) / len(lg)
            a[3] += 1
        res[name] = {
            k: {
                "n": v[3],
                "top1": round(v[0] / v[3], 3),
                "mass": round(v[1] / v[3], 3),
                "uniform": round(v[2] / v[3], 3),
            }
            for k, v in agg.items()
        }
    print(json.dumps({"model": model_id, "positions": len(items), "result": res}))
    side.close()


if __name__ == "__main__":
    main()
