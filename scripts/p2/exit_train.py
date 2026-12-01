#!/usr/bin/env python3
"""Expert-iteration evaluator for the P2 transfer test (separate evaluator study).

The locked NN7 bank (checkpoints 41/101/211) is near-uninformative: prior mass
on must-block / immediate-win moves equals the uniform baseline under every
input encoding (scripts/p2/probe_history.py).  To test whether the
metacontroller's savings survive a tactically competent evaluator, this script
trains the SAME architecture (AlphaZeroNet, gomoku7 cfg, 64 filters x 4
blocks) on self-play records produced by p2bench ``--record-policy``.

Targets: pi = recorded root visit policy (certified moves are one-hot),
z = game result from the mover's perspective.  Inputs use exactly the encoding
the engine feeds the evaluator on the search_nn path (no move history in the
request, so the Rust encoder repeats the current stones in all 8 history
planes); train and inference inputs therefore match.  8-fold symmetry
augmentation.  This evaluator is never mixed into the locked-bank primary
comparison; every arm of a transfer comparison shares it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from quartz.models_torch import AlphaZeroNet  # noqa: E402
from quartz.training_catalog import GAME_CONFIGS  # noqa: E402

N = 7


def sym_maps():
    maps = []
    for k in range(4):
        for flip in (False, True):
            m = np.zeros(N * N, dtype=np.int64)
            for i in range(N * N):
                r, c = divmod(i, N)
                if flip:
                    c = N - 1 - c
                for _ in range(k):
                    r, c = c, N - 1 - r
                m[i] = r * N + c
            maps.append(m)
    return maps


def encode_engine_nohistory(board, player):
    enc = np.zeros((17, N * N), dtype=np.float32)
    a = np.asarray(board)
    mine = (a == player).astype(np.float32)
    opp = ((a != 0) & (a != player)).astype(np.float32)
    for t in range(8):
        enc[2 * t] = mine
        enc[2 * t + 1] = opp
    if player == 1:
        enc[16] = 1.0
    return enc


def load_samples(paths):
    xs, pis, zs = [], [], []
    games = 0
    for path in paths:
        for line in open(path):
            g = json.loads(line)
            games += 1
            b = [0] * (N * N)
            p = 1
            for mv in [int(x) for x in g["opening_id"].split("_")[1:]]:
                b[mv] = p
                p = -p
            x_score = g["x_score"]
            for rec in g["moves"]:
                pi_entries = rec.get("pi")
                if pi_entries and rec.get("best", -1) >= 0:
                    pi = np.zeros(N * N, dtype=np.float32)
                    for idx, pr in pi_entries:
                        if 0 <= idx < N * N and b[idx] == 0:
                            pi[idx] = pr
                    if pi.sum() > 0:
                        pi /= pi.sum()
                        mover_score = x_score if rec["side"] == "X" else 1.0 - x_score
                        xs.append(encode_engine_nohistory(b, p))
                        pis.append(pi)
                        zs.append(2.0 * mover_score - 1.0)
                b[rec["best"]] = p
                p = -p
    return np.stack(xs), np.stack(pis), np.asarray(zs, dtype=np.float32), games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="optional checkpoint to start from")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    x, pi, z, games = load_samples(args.files)
    maps = sym_maps()
    xa = np.concatenate([x[:, :, m] for m in maps])
    pa = np.concatenate([pi[:, m] for m in maps])
    za = np.concatenate([z for _ in maps])
    perm = np.random.permutation(len(xa))
    xa, pa, za = xa[perm], pa[perm], za[perm]
    n_val = max(1, len(xa) // 20)
    cfg = dict(GAME_CONFIGS["gomoku7"])
    model = AlphaZeroNet(cfg)
    if args.init:
        raw = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model_state_dict", raw), strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    xt = torch.from_numpy(xa.reshape(-1, 17, N, N))
    pt = torch.from_numpy(pa)
    zt = torch.from_numpy(za)
    log = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = [0.0, 0.0, 0]
        for i in range(n_val, len(xt), args.batch):
            xb, pb, zb = xt[i:i + args.batch], pt[i:i + args.batch], zt[i:i + args.batch]
            logits, v = model(xb)
            lp = -(pb * F.log_softmax(logits, dim=1)).sum(1).mean()
            lv = F.mse_loss(v.view(-1), zb)
            loss = lp + lv
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot[0] += float(lp) * len(xb)
            tot[1] += float(lv) * len(xb)
            tot[2] += len(xb)
        model.eval()
        with torch.inference_mode():
            logits, v = model(xt[:n_val])
            vlp = float(-(pt[:n_val] * F.log_softmax(logits, dim=1)).sum(1).mean())
            vlv = float(F.mse_loss(v.view(-1), zt[:n_val]))
        row = {"epoch": ep, "train_policy_ce": tot[0] / tot[2], "train_value_mse": tot[1] / tot[2],
               "val_policy_ce": vlp, "val_value_mse": vlv, "elapsed_s": round(time.time() - t0, 1)}
        log.append(row)
        print(json.dumps(row), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = [{"path": p, "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in args.files]
    torch.save({"model_state_dict": model.state_dict(),
                "cfg": {k: cfg[k] for k in ("board", "ch", "actions", "filters", "blocks", "vh")},
                "provenance": {"script": "scripts/p2/exit_train.py", "games": games, "samples": int(len(x)),
                               "augmented": int(len(xa)), "sources": src, "init": args.init, "seed": args.seed,
                               "encoding": "engine_nohistory_all8", "log": log}}, out)
    print(json.dumps({"saved": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                      "games": games, "samples": int(len(x))}))


if __name__ == "__main__":
    main()
