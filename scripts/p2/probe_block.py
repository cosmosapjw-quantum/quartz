#!/usr/bin/env python3
"""Encoder/evaluator sanity probe on a forced-block position.

Compares (a) the NN prior/value from the Python training encoder with
(b) the A1 search through the Rust server on the same position, to separate
"weak evaluator" from "broken encoding path" as causes of missed blocks.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QUARTZ_NO_COMPILE", "1")
os.environ.setdefault("QUARTZ_DISABLE_NN_CACHE", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/p2"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import p2bench  # noqa: E402
from quartz.encoders import GomokuEncoder  # noqa: E402


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "101"
    # White (-1) holds 0,1,2 (row 0) and threatens 3; black (+1) to move, no win.
    board = np.zeros(49, dtype=np.int8)
    for i in (0, 1, 2):
        board[i] = -1
    for i in (24, 30, 46):  # scattered: no black line of 3, so no black win
        board[i] = 1
    player = 1
    side = p2bench.Side(f"A1@64", model_id)
    model = side.client.model
    enc = GomokuEncoder(7, 4)
    feats = enc.encode(board, player)
    with torch.inference_mode():
        logits, v = model(
            torch.from_numpy(np.asarray(feats, dtype=np.float32)).unsqueeze(0)
        )
    legal = [i for i in range(49) if board[i] == 0]
    pri = torch.softmax(logits[0, legal], 0).numpy()
    order = np.argsort(-pri)[:6]
    print(
        "python-encoder prior top6",
        [(legal[j], round(float(pri[j]), 4)) for j in order],
        "prior(block=3)",
        round(float(pri[legal.index(3)]), 4),
        "value",
        float(v),
    )
    res = side.client.search_move(board, player, side.cfg["penalty_mode"])
    pol = sorted(res.get("policy", []), key=lambda e: -e[1])[:6]
    print(
        "rust A1 search best",
        res.get("best_move"),
        "visit policy top6",
        pol,
        "value",
        res.get("value"),
    )
    side.close()


if __name__ == "__main__":
    main()
