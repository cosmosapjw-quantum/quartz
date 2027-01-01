#!/usr/bin/env python3
"""Origin162 C03: flat-prior diagnosis (R06 T1-T4) with the R07 MLP ceiling probe on the GPU.

Per lane (all 23; the R06 rule reads the seven NEXT162 lanes): training rows = the 4,096 labelled rows of the Origin161
C04 trainer (Origin159 train + Origin160 train2), calibration rows 0-127 (scoring) and 128-255 (early stopping) of
Origin159. Side = parity of the history length. The concentrated side is the parity with the larger median largest
target share on training rows.
T1  target concentration (median largest share x legal moves) and single-visit share, by side.
T2  provenance (research159.py: 512-iteration search of the frozen network; raw_policy = that search's root prior),
    plus, for Go lanes, the share of concentrated-side rows whose most visited move is the pass and whose previous move
    was a pass.
T3  top-1 agreement with the most visited move and cross-entropy against the targets, by side, on training rows and on
    calibration rows 0-127: frozen network; Origin161 C04 L students of widths 32, 64, 128 (seed mean).
T4  ridge regression from the 256 features to the one-hot most visited action, fitted on concentrated-side training
    rows (lambda by 5-fold CV over {0.1, 1, 10, 100, 1000}), scored on concentrated-side calibration rows 0-127.
MLP 256-512-512-actions ReLU network, slot logits, soft cross-entropy on concentrated-side training rows, AdamW
    (lr 1e-3, wd 1e-4), batch 256, <= 300 epochs, early stopping every 10 epochs on concentrated-side calibration rows
    128-255; scored on calibration rows 0-127 (diagnostic ceiling, not a deployable network).
Output RUN/diag162/DIAG162_C03.json."""

import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

P161 = Path(__file__).resolve().parents[1] / "quartz_origin161_distill_deploy_20261207"
sys.path.insert(0, str(P161))
import train161 as T  # noqa: E402  (read-only use of the Origin161 trainer's data and model helpers)

RUN = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin162_decision_rule_run_20261208"
)
OUT = RUN / "diag162"
SEVEN = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
)
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parities(lane):
    rows = json.load(gzip.open(T.OUT159 / "data" / lane / "train.rows.json.gz", "rt"))
    rows += json.load(gzip.open(T.OUT160 / "data" / lane / "train2.rows.json.gz", "rt"))
    cal = json.load(
        gzip.open(T.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
    )
    return (
        np.array([len(r["history"]) % 2 for r in rows[: T.ROWS]]),
        np.array([len(r["history"]) % 2 for r in cal]),
        rows[: T.ROWS],
    )


def visits_of(lane):
    a = np.load(T.OUT159 / "data" / lane / "train.npz")["visits"]
    b = np.load(T.OUT160 / "data" / lane / "train2.npz")["visits"]
    w = max(a.shape[1], b.shape[1])
    pad = lambda v: np.concatenate(
        [v, np.zeros((v.shape[0], w - v.shape[1]), v.dtype)], 1
    )
    return np.concatenate([pad(a), pad(b)])[: T.ROWS]


def np_logits(model, x):
    w, h, a = model
    z = np.maximum(x @ w["w1"].T + w["b1"], 0.0)
    return z @ w["wp"].T + w["bp"]


def slot_scores(logits, rows):
    legal = rows["legal"]
    ok = legal >= 0
    g = np.take_along_axis(logits, np.where(ok, legal, 0), 1) - T.slot_log_multiplicity(
        legal
    )
    return np.where(ok, g, -1e30), ok


def agreement(scores, ok, P, mask):
    if mask.sum() == 0:
        return None, None
    s, o, p = scores[mask], ok[mask], P[mask]
    top = (s.argmax(1) == p.argmax(1)).mean()
    m = s - s.max(1, keepdims=True)
    logp = m - np.log(np.where(o, np.exp(m), 0).sum(1, keepdims=True))
    ce = -(np.where(o, p * logp, 0)).sum(1).mean()
    return float(top), float(ce)


def ridge_probe(rows, cal, side_tr, side_cal, actions):
    X = np.concatenate(
        [rows["x"][side_tr], np.ones((side_tr.sum(), 1), np.float32)], 1
    ).astype(np.float64)
    best_slot = rows["P"][side_tr].argmax(1)
    best_action = rows["legal"][side_tr][np.arange(len(best_slot)), best_slot]
    Y = np.zeros((len(X), actions))
    Y[np.arange(len(X)), best_action] = 1.0
    folds = np.arange(len(X)) % 5
    cv = {}
    for lam in LAMBDAS:
        hits = 0
        for f in range(5):
            tr, te = folds != f, folds == f
            W = np.linalg.solve(
                X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Y[tr]
            )
            sub = {k: v[side_tr][te] for k, v in rows.items() if k in ("legal", "P")}
            sc, ok = slot_scores(X[te] @ W, sub)
            hits += (sc.argmax(1) == sub["P"].argmax(1)).sum()
        cv[lam] = hits / len(X)
    lam = max(LAMBDAS, key=lambda l: (cv[l], l))
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    Xc = np.concatenate(
        [cal["x"][:128][side_cal], np.ones((side_cal.sum(), 1), np.float32)], 1
    )
    sub = {k: v[:128][side_cal] for k, v in cal.items() if k in ("legal", "P")}
    sc, ok = slot_scores(Xc @ W, sub)
    return dict(
        lambda_=lam,
        cv_top1=cv,
        cal_top1=float((sc.argmax(1) == sub["P"].argmax(1)).mean()),
        train_rows=int(side_tr.sum()),
        cal_rows=int(side_cal.sum()),
    )


def mlp_probe(rows, cal, side_tr, side_es, side_sel, actions, seed=162):
    g = torch.Generator(device="cpu").manual_seed(seed)
    dims = (256, 512, 512, actions)
    params = []
    for i in range(3):
        bound = 1 / np.sqrt(dims[i])
        params += [
            ((torch.rand(dims[i + 1], dims[i], generator=g) * 2 - 1) * bound)
            .to(DEVICE)
            .requires_grad_(),
            ((torch.rand(dims[i + 1], generator=g) * 2 - 1) * bound)
            .to(DEVICE)
            .requires_grad_(),
        ]

    def split(src, mask):
        legal = torch.tensor(src["legal"][mask], device=DEVICE)
        ok = legal >= 0
        return dict(
            x=torch.tensor(src["x"][mask], device=DEVICE),
            legal=torch.where(ok, legal, 0),
            ok=ok,
            logn=torch.tensor(
                T.slot_log_multiplicity(src["legal"][mask]), device=DEVICE
            ),
            P=torch.tensor(src["P"][mask], device=DEVICE),
        )

    tr = split(rows, side_tr)
    es = split({k: v[128:256] for k, v in cal.items()}, side_es)
    sel = split({k: v[:128] for k, v in cal.items()}, side_sel)

    def scores(s, idx=None):
        x = s["x"] if idx is None else s["x"][idx]
        h = x
        for i in range(2):
            h = torch.relu(h @ params[2 * i].T + params[2 * i + 1])
        logits = h @ params[4].T + params[5]
        legal, ok, logn = (
            (s["legal"], s["ok"], s["logn"])
            if idx is None
            else (s["legal"][idx], s["ok"][idx], s["logn"][idx])
        )
        return (logits.gather(1, legal) - logn).masked_fill(~ok, -1e9)

    def ce(s, idx=None):
        sc = scores(s, idx)
        P = s["P"] if idx is None else s["P"][idx]
        return -(P * torch.log_softmax(sc, 1)).sum(1).mean()

    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    best, best_state, best_epoch = float("inf"), None, 0
    n = tr["x"].shape[0]
    for epoch in range(1, 301):
        perm = torch.randperm(n, generator=g).to(DEVICE)
        for k in range(0, n, 256):
            loss = ce(tr, perm[k : k + 256])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            with torch.no_grad():
                v = float(ce(es))
            if v < best:
                best, best_epoch, best_state = (
                    v,
                    epoch,
                    [p.detach().clone() for p in params],
                )
    with torch.no_grad():
        for p, b in zip(params, best_state):
            p.copy_(b)
        top = float((scores(sel).argmax(1) == sel["P"].argmax(1)).float().mean())
        train_top = float((scores(tr).argmax(1) == tr["P"].argmax(1)).float().mean())
    return dict(
        cal_top1=top,
        train_top1=train_top,
        best_epoch=best_epoch,
        es_ce=best,
        train_rows=int(n),
        es_rows=int(es["x"].shape[0]),
        cal_rows=int(sel["x"].shape[0]),
    )


def lane_diag(lane):
    rows = T.labelled_rows(lane)
    cal = T.sparse_rows(T.OUT159 / "data" / lane / "calibration.npz")
    par_tr, par_cal, meta = parities(lane)
    actions = T.read_model(T.FROZEN / f"{lane}.bin")[2]
    tmax = rows["P"].max(1)
    nlegal = (rows["legal"] >= 0).sum(1)
    side = int(np.argmax([np.median(tmax[par_tr == p]) for p in (0, 1)]))
    vis = visits_of(lane)
    out = dict(
        lane=lane, concentrated_side=side, actions=int(actions), t1={}, t3={}, t2={}
    )
    for p in (0, 1):
        m = par_tr == p
        v = vis[m]
        out["t1"][f"parity{p}"] = dict(
            rows=int(m.sum()),
            median_concentration=float(np.median(tmax[m] * nlegal[m])),
            median_target_max=float(np.median(tmax[m])),
            single_visit_share=float((v == 1).sum() / max((v > 0).sum(), 1)),
        )
    # T2 (Go lanes): pass as the target and as the previous move, concentrated side
    if lane.startswith("go") and not lane.startswith("gomoku"):
        m = par_tr == side
        best_action = rows["legal"][np.arange(len(rows["legal"])), rows["P"].argmax(1)]
        pass_action = actions - 1  # Go encoding: n*n board points, then the pass
        # assumes move id == action index for Go (the pass is the last id); stated in C03
        prev_pass = np.array(
            [bool(r["history"]) and int(r["history"][-1]) == pass_action for r in meta]
        )
        out["t2"] = dict(
            target_is_pass_share=float((best_action[m] == pass_action).mean()),
            previous_move_pass_share=float(prev_pass[m].mean()),
            other_side_target_is_pass_share=float(
                (best_action[~m] == pass_action).mean()
            ),
            pass_action_index=int(pass_action),
        )
    models = {
        "frozen": (
            T.read_model(T.FROZEN / f"{lane}.bin"),
            str(T.FROZEN / f"{lane}.bin"),
        )
    }
    reg = json.loads((T.OUT / "c04" / lane / "TRAIN161.json").read_text())["models"]
    for name, rec in reg.items():
        if rec["arm"] == "L" and rec["width"] in (32, 64, 128):
            path = T.OUT / "c04" / lane / (name + ".bin")
            assert sha(path) == rec["sha256"], name
            models[name] = (T.read_model(path), str(path))
    calsel = {k: v[:128] for k, v in cal.items()}
    for name, (model, _) in models.items():
        res = {}
        for split, src, par in (
            ("train", rows, par_tr),
            ("cal", calsel, par_cal[:128]),
        ):
            sc, ok = slot_scores(np_logits(model, src["x"]), src)
            for p in (0, 1):
                res[f"{split}_p{p}"] = agreement(sc, ok, src["P"], par == p)
        out["t3"][name] = res

    def seed_mean(width, key):
        vals = [
            v[key][0]
            for k, v in out["t3"].items()
            if k.startswith(f"L_w{width}_") and v[key][0] is not None
        ]
        return float(np.mean(vals)) if vals else None

    key = f"cal_p{side}"
    out["t3_summary"] = {
        "frozen": out["t3"]["frozen"][key][0],
        **{f"L_w{w}": seed_mean(w, key) for w in (32, 64, 128)},
    }
    side_tr, side_cal = par_tr == side, par_cal[:128] == side
    out["t4_ridge"] = ridge_probe(rows, cal, side_tr, side_cal, actions)
    best_net = max(v for v in out["t3_summary"].values() if v is not None)
    out["headroom"] = out["t4_ridge"]["cal_top1"] - best_net
    t0 = time.time()
    out["mlp"] = mlp_probe(
        rows, cal, side_tr, par_cal[128:256] == side, side_cal, actions
    )
    out["mlp"]["gpu_wall_s"] = time.time() - t0
    out["mlp_headroom"] = out["mlp"]["cal_top1"] - best_net
    print(
        "DIAG162",
        lane,
        "side",
        side,
        "nets",
        {
            k: (round(v, 3) if v is not None else None)
            for k, v in out["t3_summary"].items()
        },
        "ridge",
        round(out["t4_ridge"]["cal_top1"], 3),
        "mlp",
        round(out["mlp"]["cal_top1"], 3),
        "headroom",
        round(out["headroom"], 3),
        flush=True,
    )
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lanes = sorted(p.name for p in (T.OUT159 / "data").iterdir() if p.is_dir())
    cpu0, wall0 = time.process_time(), time.time()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    results = {lane: lane_diag(lane) for lane in lanes}
    triggered = [l for l in SEVEN if results[l]["headroom"] >= 0.05]
    value = dict(
        schema="origin162_flat_diagnosis/v1",
        device=DEVICE,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        lanes=results,
        rule=dict(
            seven=list(SEVEN),
            headroom_threshold=0.05,
            lanes_needed=4,
            lanes_with_headroom=triggered,
            retrain=len(triggered) >= 4,
        ),
        gpu_wall_s=sum(r["mlp"]["gpu_wall_s"] for r in results.values()),
        process_cpu_s=time.process_time() - cpu0,
        wall_s=time.time() - wall0,
        producer_sha256=sha(__file__),
        trainer161_sha256=sha(P161 / "train161.py"),
    )
    (OUT / "DIAG162_C03.json").write_text(
        json.dumps(value, indent=1, sort_keys=True, default=float) + "\n"
    )
    print(
        "DIAG162_RULE",
        json.dumps(value["rule"]),
        "gpu_wall_s",
        round(value["gpu_wall_s"], 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
