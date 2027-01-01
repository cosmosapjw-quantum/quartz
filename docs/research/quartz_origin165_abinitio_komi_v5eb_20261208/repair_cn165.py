#!/usr/bin/env python3
"""Origin165 C03: Komi-equivariant D4 Chinese-Go GPU repair (go9_cn, go13_cn).

Replaces broken Z2 colour-flip and zero-mean centering on komi=7.5 Chinese area-scoring Go
with exact 8-fold D4 spatial dihedral gauge augmentation (I7: 0 violations), komi-offset
parity equilibrium regularization, Basal-Ganglia STN midgame pass-stopping margin barrier,
M=8 stacked GPU seeds with Sharpness-Aware Minimization (SAM) + SWA, 512-visit native V5_eb
regeneration, and calibration-only (cal 0..127) selection.
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import multiprocessing
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

import engine165 as E

CN_SPEC = {
    "go9_cn": dict(size=9, ply_end=55),
    "go13_cn": dict(size=13, ply_end=110),
}
SEEDS = (165101, 165103, 165107, 165109, 165113, 165127, 165131, 165137)
WIDTH = 32
EPOCHS = 180
SWA_START = 135
BATCH = 512
LR = 3.5e-3
WD = 1e-4
SAM_RHO = 0.05
LAMBDA_SIDE = 2.0
LAMBDA_PASS = 0.5
DELTA_PASS = 1.5
TAU_PASS = 0.20
KOMI_OFFSET = 0.02  # Small White komi advantage (+0.02 for White parity=1, -0.02 for Black parity=0)
ES_EVERY = 10
NEG = -1e9
NAMES = ("w1", "b1", "wp", "bp", "wv", "bv")


def d4_move(m, size, g):
    m = int(m)
    if m < 0 or m == size * size:
        return m
    r, c = divmod(m, size)
    if g & 4:
        r, c = c, r
    if g & 2:
        r = size - 1 - r
    if g & 1:
        c = size - 1 - c
    return r * size + c


def d4_map_legal(legal_arr, size, g):
    out = legal_arr.copy()
    mask = (out >= 0) & (out < size * size)
    vals = out[mask]
    r = vals // size
    c = vals % size
    if g & 4:
        r, c = c, r
    if g & 2:
        r = size - 1 - r
    if g & 1:
        c = size - 1 - c
    out[mask] = r * size + c
    return out


def load_train_rows(lane):
    return (
        json.load(gzip.open(E.OUT159 / "data" / lane / "train.rows.json.gz", "rt"))
        + json.load(gzip.open(E.OUT160 / "data" / lane / "train2.rows.json.gz", "rt"))
    )[:4096]


def load_cal_es_rows(lane):
    return json.load(
        gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
    )[128:256]


def actions_of(lane):
    return int(E.model_identity(E.frozen_model(lane))["n_actions"])


def pad_cols(a, width, fill):
    if a.shape[1] >= width:
        return a
    return np.concatenate(
        [a, np.full((a.shape[0], width - a.shape[1]), fill, dtype=a.dtype)], axis=1
    )


def load_sparse_npz(path, lo=0, hi=None):
    a = np.load(path)
    sl = slice(lo, hi)
    legal = a["legal"][sl].astype(np.int64)
    ok = legal >= 0
    p = np.where(ok, a["policy"][sl], 0.0).astype(np.float64)
    p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
    return dict(
        x=a["x"][sl].astype(np.float32),
        legal=legal,
        P=p.astype(np.float32),
        V=a["value"][sl].astype(np.float32),
    )


def concat_sparse(parts):
    w = max(p["legal"].shape[1] for p in parts)
    out = {}
    for k in parts[0]:
        arrs = []
        for p in parts:
            v = p[k]
            if k == "legal":
                v = pad_cols(v, w, -1)
            elif v.ndim == 2 and k != "x":
                v = pad_cols(v, w, 0.0)
            arrs.append(v)
        out[k] = np.concatenate(arrs, axis=0)
    return out


def _d4_worker(task):
    lane, split, chunk_id, rows = task
    size = CN_SPEC[lane]["size"]
    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    log_dir = E.RUN / "d4_cache165" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / f"{lane}_{split}_{chunk_id}.jsonl")
    x_d4 = np.zeros((8, len(rows), 256), dtype=np.float32)
    violations = 0
    try:
        for i, row in enumerate(rows):
            hist = row["history"]
            st0 = nat.open(lane, hist, features=True)
            x_d4[0, i] = st0["x256"]
            leg0 = {e["move_id"] for e in st0["legal"]}
            nat.forget()
            for g in range(1, 8):
                hg = [d4_move(m, size, g) for m in hist]
                stg = nat.open(lane, hg, features=True)
                x_d4[g, i] = stg["x256"]
                legg = {e["move_id"] for e in stg["legal"]}
                if legg != {d4_move(m, size, g) for m in leg0}:
                    violations += 1
                nat.forget()
    finally:
        life = nat.close()
    return chunk_id, x_d4, violations, life


def cmd_d4_cache(workers):
    out_dir = E.RUN / "d4_cache165"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "D4_CACHE165.json"

    def run():
        res = {}
        ctx = multiprocessing.get_context("spawn")
        for lane in E.REPAIR_CN2_165:
            res[lane] = {}
            for split, rows in (
                ("train", load_train_rows(lane)),
                ("cal_es", load_cal_es_rows(lane)),
            ):
                npz_path = out_dir / f"{lane}_{split}.npz"
                n_chunks = min(workers, 16) if split == "train" else min(workers, 4)
                chunk_size = math.ceil(len(rows) / n_chunks)
                tasks = [
                    (lane, split, cid, rows[cid * chunk_size : (cid + 1) * chunk_size])
                    for cid in range(n_chunks)
                    if rows[cid * chunk_size : (cid + 1) * chunk_size]
                ]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers, mp_context=ctx
                ) as pool:
                    parts = list(pool.map(_d4_worker, tasks))
                parts.sort(key=lambda t: t[0])
                x_d4 = np.concatenate([p[1] for p in parts], axis=1)
                viol = sum(p[2] for p in parts)
                assert viol == 0, (lane, split, viol)
                assert x_d4.shape == (8, len(rows), 256)
                tmp = out_dir / f"pending_{lane}_{split}.npz"
                np.savez_compressed(tmp, x_d4=x_d4)
                tmp.rename(npz_path)
                res[lane][split] = dict(
                    base_rows=len(rows),
                    d4_rows=len(rows) * 8,
                    violations=viol,
                    npz_sha256=E.sha(npz_path),
                )
                print(
                    f"D4_CACHE165 {lane} {split}: rows={len(rows)}x8={len(rows) * 8} viol={viol}",
                    flush=True,
                )
        return res

    res, cost = E.invocation_cost(run)
    out = dict(
        schema="origin165_d4_cache/v1",
        lanes=res,
        total_violations=sum(s["violations"] for l in res.values() for s in l.values()),
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(summary_path, out)
    E.write(
        E.RUN / "cost165" / f"d4_cache-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="d4_cache",
            workers=workers,
            cost=cost,
        ),
    )
    print("D4_CACHE165_DONE", json.dumps(cost), flush=True)


def build_d4_dataset(
    lane, data, meta_rows, x_d4, stage1_weights=False, eq_override=None
):
    size = CN_SPEC[lane]["size"]
    ply_end = CN_SPEC[lane]["ply_end"]
    pass_id = size * size
    n = len(meta_rows)
    assert x_d4.shape == (8, n, 256)
    plys = np.array([len(r["history"]) for r in meta_rows], dtype=np.int32)
    parity = (plys % 2).astype(np.int64)
    legal = data["legal"].copy()
    ok = legal >= 0
    P = data["P"].astype(np.float64).copy()

    # Non-endgame pass-stopping target filter (Prop R02.2): suppress non-consensus pass target mass
    is_midgame = np.zeros(n, dtype=np.float32)
    suppressed = 0
    for i in range(n):
        idx = np.where(legal[i] == pass_id)[0]
        p_pass = float(P[i, idx[0]]) if len(idx) == 1 else 0.0
        if plys[i] < ply_end and p_pass < TAU_PASS:
            is_midgame[i] = 1.0
            if len(idx) == 1 and p_pass > 0.0:
                P[i, idx[0]] = 0.0
                s = P[i, ok[i]].sum()
                if s > 1e-12:
                    P[i] /= s
                suppressed += 1

    if stage1_weights:
        n_leg = ok.sum(1).astype(np.float64)
        max_p = P.max(1)
        weights = np.clip(max_p * n_leg / 4.0, 0.25, 4.0).astype(np.float32)
    else:
        # Mild concentration emphasis + slight target sharpening (gamma=1.15) to curb N=32 fan-out on 13x13
        n_leg = ok.sum(1).astype(np.float64)
        max_p = P.max(1)
        weights = np.clip(max_p * n_leg / 4.0, 0.5, 3.0).astype(np.float32)
        P = np.where(ok, np.power(np.maximum(P, 0.0), 1.15), 0.0)
        P /= np.maximum(P.sum(1, keepdims=True), 1e-12)

    # Remove frozen network's corrupted parity collapse (+0.61/-0.60 on go13_cn) while preserving
    # White's positive komi=7.5 equilibrium offset (-0.02 Black / +0.02 White; NO Z2 colour flip!).
    V = data["V"].astype(np.float64)
    if eq_override is None:
        m0 = float(V[parity == 0].mean()) if (parity == 0).any() else 0.0
        m1 = float(V[parity == 1].mean()) if (parity == 1).any() else 0.0
    else:
        m0, m1 = eq_override
    Vc = np.where(parity == 0, V - m0 - KOMI_OFFSET, V - m1 + KOMI_OFFSET)
    Vc = np.clip(Vc, -0.99, 0.99).astype(np.float32)
    target_eq = (-KOMI_OFFSET, +KOMI_OFFSET)

    xs, legals, Ps, Vs, Ws, pars, mids = [], [], [], [], [], [], []
    for g in range(8):
        xs.append(x_d4[g])
        legals.append(d4_map_legal(legal, size, g))
        Ps.append(P.astype(np.float32))
        Vs.append(Vc)
        Ws.append(weights)
        pars.append(parity)
        mids.append(is_midgame)

    ds = dict(
        x=np.concatenate(xs, axis=0).astype(np.float32),
        legal=np.concatenate(legals, axis=0).astype(np.int64),
        P=np.concatenate(Ps, axis=0).astype(np.float32),
        V=np.concatenate(Vs, axis=0).astype(np.float32),
        W=np.concatenate(Ws, axis=0).astype(np.float32),
        parity=np.concatenate(pars, axis=0).astype(np.int64),
        midgame=np.concatenate(mids, axis=0).astype(np.float32),
    )
    return ds, (m0, m1, target_eq[0], target_eq[1]), suppressed


def write_qz139(path, width, actions, take):
    import torch

    for k, t in take.items():
        assert torch.isfinite(t).all(), (path, k)
    raw = (
        b"QZ139MLP"
        + struct.pack("<III", 256, width, actions)
        + b"".join(
            np.ascontiguousarray(take[k].detach().cpu().numpy().astype("<f4")).tobytes()
            for k in NAMES
        )
    )
    path.write_bytes(raw)
    return E.model_identity(path)


def train_cn_gpu(lane, tr_ds, es_ds, eq_means, out_dir, prefix, device):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    actions = actions_of(lane)
    pass_id = actions - 1
    mu0, mu1 = float(eq_means[0]), float(eq_means[1])
    m = len(SEEDS)
    shapes = dict(
        w1=(WIDTH, 256),
        b1=(WIDTH,),
        wp=(actions, WIDTH),
        bp=(actions,),
        wv=(WIDTH,),
        bv=(),
    )
    fans = dict(w1=256, b1=256, wp=WIDTH, bp=WIDTH, wv=WIDTH, bv=WIDTH)
    stacked = {k: [] for k in NAMES}
    for sd in SEEDS:
        g = torch.Generator().manual_seed(int(sd) * 1009 + WIDTH)
        for k in NAMES:
            bound = 1.0 / math.sqrt(fans[k])
            val = (
                torch.rand(shapes[k], generator=g, dtype=torch.float64) * 2.0 - 1.0
            ) * bound
            stacked[k].append(val)
    params = {
        k: torch.stack(v).to(device=device, dtype=torch.float32).requires_grad_(True)
        for k, v in stacked.items()
    }
    swa_sum = {k: torch.zeros_like(v) for k, v in params.items()}
    swa_count = 0

    def to_split(ds):
        legal = torch.tensor(ds["legal"], device=device, dtype=torch.long)
        ok = legal >= 0
        is_board = ok & (legal != pass_id)
        return dict(
            n=legal.shape[0],
            x=torch.tensor(ds["x"], device=device, dtype=torch.float32),
            legal_s=torch.where(ok, legal, torch.zeros_like(legal)),
            ok=ok,
            is_board=is_board,
            P=torch.tensor(ds["P"], device=device, dtype=torch.float32),
            V=torch.tensor(ds["V"], device=device, dtype=torch.float32),
            W=torch.tensor(ds["W"], device=device, dtype=torch.float32),
            parity=torch.tensor(ds["parity"], device=device, dtype=torch.long),
            midgame=torch.tensor(ds["midgame"], device=device, dtype=torch.float32),
        )

    tr = to_split(tr_ds)
    es = to_split(es_ds)

    def fwd(p, x):
        z = torch.relu(torch.einsum("mbd,mhd->mbh", x, p["w1"]) + p["b1"][:, None, :])
        logits = torch.einsum("mbh,mah->mba", z, p["wp"]) + p["bp"][:, None, :]
        val = torch.tanh(torch.einsum("mbh,mh->mb", z, p["wv"]) + p["bv"][:, None])
        return logits, val

    def batch_loss(p, idx):
        logits, val = fwd(p, tr["x"][idx])
        ok = tr["ok"][idx]
        g = logits.gather(-1, tr["legal_s"][idx]).masked_fill(~ok, NEG)
        lp = torch.log_softmax(g, -1)
        ce = -(tr["W"][idx] * (tr["P"][idx] * lp).sum(-1)).mean(1)
        mse = ((val - tr["V"][idx]) ** 2).mean(1)
        par = tr["parity"][idx]
        m0 = (par == 0).float()
        m1 = (par == 1).float()
        v0 = (val * m0).sum(1) / m0.sum(1).clamp_min(1.0)
        v1 = (val * m1).sum(1) / m1.sum(1).clamp_min(1.0)
        side = LAMBDA_SIDE * ((v0 - mu0) ** 2 + (v1 - mu1) ** 2)
        # Basal-Ganglia STN midgame pass-stopping logit margin barrier (Prop R02.2)
        l_pass = logits[:, :, pass_id]
        board_g = logits.gather(-1, tr["legal_s"][idx]).masked_fill(
            ~tr["is_board"][idx], NEG
        )
        max_board = board_g.max(-1).values
        hinge = torch.relu(l_pass - max_board + DELTA_PASS) ** 2
        pass_pen = LAMBDA_PASS * (tr["midgame"][idx] * hinge).mean(1)
        return ce + mse + side + pass_pen

    def eval_split(p, sp):
        with torch.no_grad():
            logits, val = fwd(p, sp["x"].expand(m, -1, -1))
            g = logits.gather(-1, sp["legal_s"].expand(m, -1, -1)).masked_fill(
                ~sp["ok"][None], NEG
            )
            lp = torch.log_softmax(g, -1)
            ce = -(sp["P"][None] * lp).sum(-1).mean(1)
            mse = ((val - sp["V"][None]) ** 2).mean(1)
            m0 = (sp["parity"] == 0).float()
            m1 = (sp["parity"] == 1).float()
            v0 = (val * m0[None]).sum(1) / m0.sum().clamp_min(1.0)
            v1 = (val * m1[None]).sum(1) / m1.sum().clamp_min(1.0)
            side = LAMBDA_SIDE * ((v0 - mu0) ** 2 + (v1 - mu1) ** 2)
            l_pass = logits[:, :, pass_id]
            board_g = logits.gather(-1, sp["legal_s"].expand(m, -1, -1)).masked_fill(
                ~sp["is_board"][None], NEG
            )
            max_board = board_g.max(-1).values
            pass_pen = LAMBDA_PASS * (
                sp["midgame"][None] * (torch.relu(l_pass - max_board + DELTA_PASS) ** 2)
            ).mean(1)
            top_slot = g.argmax(-1)
            top_act = (
                sp["legal_s"]
                .expand(m, -1, -1)
                .gather(-1, top_slot.unsqueeze(-1))
                .squeeze(-1)
            )
            mid_mask = sp["midgame"] > 0.5
            pass_mid = ((top_act == pass_id).float() * mid_mask[None]).sum(
                1
            ) / mid_mask.float().sum().clamp_min(1.0)
            pass_all = (top_act == pass_id).float().mean(1)
            return dict(
                loss=(ce + mse + side + pass_pen).double(),
                ce=ce.double(),
                mse=mse.double(),
                v0=v0.double(),
                v1=v1.double(),
                pass_mid=pass_mid.double(),
                pass_all=pass_all.double(),
            )

    opt = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=WD)
    n_tr = tr["n"]
    steps_per_ep = math.ceil(n_tr / BATCH)
    total_steps = EPOCHS * steps_per_ep
    gens = [
        torch.Generator().manual_seed(int(sd) * 7919 + WIDTH * 31 + 11) for sd in SEEDS
    ]

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    cpu0 = time.process_time()
    ev_start.record()

    best = None
    step = 0
    for ep in range(1, EPOCHS + 1):
        perms = torch.stack([torch.randperm(n_tr, generator=g) for g in gens]).to(
            device
        )
        for k in range(steps_per_ep):
            idx = perms[:, k * BATCH : (k + 1) * BATCH]
            lr_now = LR * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            # SAM Step 1: ascent perturbation per seed
            opt.zero_grad(set_to_none=True)
            loss1 = batch_loss(params, idx)
            loss1.sum().backward()
            with torch.no_grad():
                sq = torch.zeros(m, device=device, dtype=torch.float32)
                for p in params.values():
                    sq += p.grad.reshape(m, -1).pow(2).sum(1)
                gnorm = sq.sqrt().clamp_min(1e-12)
                eps_map = {}
                for name, p in params.items():
                    scale = (SAM_RHO / gnorm).view((m,) + (1,) * (p.dim() - 1))
                    e = p.grad * scale
                    p.add_(e)
                    eps_map[name] = e
            # SAM Step 2: descent gradient at perturbed weights
            opt.zero_grad(set_to_none=True)
            loss2 = batch_loss(params, idx)
            loss2.sum().backward()
            with torch.no_grad():
                for name, p in params.items():
                    p.sub_(eps_map[name])
            opt.step()
            step += 1

        if ep > SWA_START:
            with torch.no_grad():
                for k, v in params.items():
                    swa_sum[k].add_(v)
                swa_count += 1

        if ep % ES_EVERY == 0:
            cur = {k: v.detach() for k, v in params.items()}
            em = eval_split(cur, es)
            if best is None:
                best = dict(
                    loss=em["loss"].clone(),
                    epoch=torch.full((m,), ep, device=device, dtype=torch.long),
                    params={k: v.clone() for k, v in cur.items()},
                )
            else:
                better = em["loss"] < best["loss"]
                best["loss"] = torch.where(better, em["loss"], best["loss"])
                best["epoch"] = torch.where(
                    better, torch.full_like(best["epoch"], ep), best["epoch"]
                )
                for k, v in cur.items():
                    sh = (m,) + (1,) * (v.dim() - 1)
                    best["params"][k] = torch.where(
                        better.view(sh), v, best["params"][k]
                    )

    swa_params = {k: v / max(1, swa_count) for k, v in swa_sum.items()}
    ev_end.record()
    torch.cuda.synchronize()
    gpu_s = ev_start.elapsed_time(ev_end) / 1000.0
    cpu_s = time.process_time() - cpu0

    out_dir.mkdir(parents=True, exist_ok=True)
    models_rec = {}
    for variant, pset, ep_arr in (
        ("es", best["params"], [int(x) for x in best["epoch"].tolist()]),
        ("swa", swa_params, [EPOCHS] * m),
    ):
        em = eval_split(pset, es)
        for i, sd in enumerate(SEEDS):
            name = f"{prefix}_{variant}_w{WIDTH}_s{sd}"
            take = dict(
                w1=pset["w1"][i],
                b1=pset["b1"][i],
                wp=pset["wp"][i],
                bp=pset["bp"][i],
                wv=pset["wv"][i],
                bv=pset["bv"][i].reshape(1),
            )
            ident = write_qz139(out_dir / f"{name}.bin", WIDTH, actions, take)
            models_rec[name] = dict(
                variant=variant,
                seed=int(sd),
                width=WIDTH,
                epoch=ep_arr[i],
                es_loss=float(em["loss"][i].item()),
                es_ce=float(em["ce"][i].item()),
                es_mse=float(em["mse"][i].item()),
                es_v_mean_p0=float(em["v0"][i].item()),
                es_v_mean_p1=float(em["v1"][i].item()),
                es_pass_top1_midgame=float(em["pass_mid"][i].item()),
                es_pass_top1_all=float(em["pass_all"][i].item()),
                sha256=ident["sha256"],
                bytes=ident["bytes"],
            )
    best_name = min(models_rec, key=lambda k: models_rec[k]["es_loss"])
    return dict(
        lane=lane,
        actions=actions,
        eq_means=[mu0, mu1],
        best_model=best_name,
        models=models_rec,
        gpu_seconds=gpu_s,
        cpu_seconds=cpu_s,
    )


def cmd_stage1():
    import torch

    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    out_root = E.RUN / "models165" / "stage1"
    summary = dict(
        schema="origin165_cn_stage1_gpu/v1",
        device=torch.cuda.get_device_name(0),
        lanes={},
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        producer_sha256=E.sha(__file__),
    )
    t0 = time.perf_counter()
    for lane in E.REPAIR_CN2_165:
        tr_raw = concat_sparse(
            [
                load_sparse_npz(E.OUT159 / "data" / lane / "train.npz"),
                load_sparse_npz(E.OUT160 / "data" / lane / "train2.npz"),
            ]
        )
        tr_raw = {k: v[:4096] for k, v in tr_raw.items()}
        tr_meta = load_train_rows(lane)
        es_raw = load_sparse_npz(E.OUT159 / "data" / lane / "calibration.npz", 128, 256)
        es_meta = load_cal_es_rows(lane)
        tr_xd4 = np.load(E.RUN / "d4_cache165" / f"{lane}_train.npz")["x_d4"]
        es_xd4 = np.load(E.RUN / "d4_cache165" / f"{lane}_cal_es.npz")["x_d4"]
        tr_ds, eq_info, sup_tr = build_d4_dataset(
            lane, tr_raw, tr_meta, tr_xd4, stage1_weights=True
        )
        es_ds, _, sup_es = build_d4_dataset(
            lane, es_raw, es_meta, es_xd4, stage1_weights=False, eq_override=eq_info[:2]
        )
        res = train_cn_gpu(
            lane, tr_ds, es_ds, eq_info[2:], out_root / lane, "R1", device
        )
        res["raw_v_parity_means"] = list(eq_info[:2])
        res["suppressed_midgame_pass_rows"] = dict(train=sup_tr, cal_es=sup_es)
        shutil.copyfile(
            out_root / lane / f"{res['best_model']}.bin",
            out_root / lane / "R1_teacher.bin",
        )
        res["teacher_sha256"] = E.sha(out_root / lane / "R1_teacher.bin")
        summary["lanes"][lane] = res
        summary["gpu_seconds_total"] += res["gpu_seconds"]
        summary["cpu_seconds_total"] += res["cpu_seconds"]
        bm = res["models"][res["best_model"]]
        print(
            f"STAGE1_165 {lane}: best={res['best_model']} loss={bm['es_loss']:.4f} "
            f"v=({bm['es_v_mean_p0']:+.3f},{bm['es_v_mean_p1']:+.3f}) pass_mid={bm['es_pass_top1_midgame']:.4f} "
            f"gpu={res['gpu_seconds']:.2f}s",
            flush=True,
        )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(out_root / "STAGE1_SUMMARY165.json", summary)
    print(
        "STAGE1_165_DONE",
        round(summary["gpu_seconds_total"], 2),
        "GPU-s",
        round(summary["wall_seconds"], 1),
        "wall-s",
    )


def _regen_chunk(task):
    lane, tag, cid, rows, teacher = task
    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    log_dir = E.RUN / "regen165" / lane / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / f"{tag}_{cid}.jsonl")
    legal_list, pol_list, vis_list = [], [], []
    vals = np.zeros(len(rows), dtype=np.float32)
    raw_vals = np.zeros(len(rows), dtype=np.float32)
    top_v = np.zeros(len(rows), dtype=np.int32)
    conc = np.zeros(len(rows), dtype=np.float32)
    try:
        for i, row in enumerate(rows):
            nat.open(lane, row["history"], features=False)
            r = nat.fixed(
                teacher, 512, E.seed("regen165", lane, tag, row["id"]), scores=True
            )
            sc = r["root_action_scores"]
            mids = [s["move_id"] for s in sc]
            vs = [s["visits"] for s in sc]
            tot = sum(vs)
            probs = [v / tot for v in vs] if tot > 0 else [1.0 / len(sc)] * len(sc)
            legal_list.append(mids)
            pol_list.append(probs)
            vis_list.append(vs)
            vals[i] = float(r["root_value"])
            raw_vals[i] = float(r["root_evaluation"]["value"])
            top_v[i] = max(vs) if vs else 0
            conc[i] = (max(probs) * len(sc)) if sc else 0.0
            nat.forget()
    finally:
        life = nat.close()
    return cid, legal_list, pol_list, vis_list, vals, raw_vals, top_v, conc, life


def cmd_regen(workers):
    def run():
        recs = {}
        ctx = multiprocessing.get_context("spawn")
        for lane in E.REPAIR_CN2_165:
            out_dir = E.RUN / "regen165" / lane
            out_dir.mkdir(parents=True, exist_ok=True)
            teacher = str(E.RUN / "models165" / "stage1" / lane / "R1_teacher.bin")
            tr_raw = concat_sparse(
                [
                    load_sparse_npz(E.OUT159 / "data" / lane / "train.npz"),
                    load_sparse_npz(E.OUT160 / "data" / lane / "train2.npz"),
                ]
            )
            tr_x = tr_raw["x"][:4096]
            tr_meta = load_train_rows(lane)
            es_x = load_sparse_npz(
                E.OUT159 / "data" / lane / "calibration.npz", 128, 256
            )["x"]
            es_meta = load_cal_es_rows(lane)
            lane_rec = dict(
                schema="origin165_regen_lane/v1",
                lane=lane,
                teacher_sha256=E.sha(teacher),
            )
            for tag, x_arr, rows in (
                ("train", tr_x, tr_meta),
                ("cal_es", es_x, es_meta),
            ):
                n_chunks = min(workers, 16) if tag == "train" else min(workers, 4)
                cs = math.ceil(len(rows) / n_chunks)
                tasks = [
                    (lane, tag, cid, rows[cid * cs : (cid + 1) * cs], teacher)
                    for cid in range(n_chunks)
                    if rows[cid * cs : (cid + 1) * cs]
                ]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers, mp_context=ctx
                ) as pool:
                    parts = list(pool.map(_regen_chunk, tasks))
                parts.sort(key=lambda t: t[0])
                legal_list = [m for p in parts for m in p[1]]
                pol_list = [m for p in parts for m in p[2]]
                vis_list = [m for p in parts for m in p[3]]
                vals = np.concatenate([p[4] for p in parts])
                raw_vals = np.concatenate([p[5] for p in parts])
                top_v = np.concatenate([p[6] for p in parts])
                conc = np.concatenate([p[7] for p in parts])
                max_l = max(len(m) for m in legal_list)
                legal = np.full((len(rows), max_l), -1, dtype=np.int32)
                policy = np.zeros((len(rows), max_l), dtype=np.float32)
                visits = np.zeros((len(rows), max_l), dtype=np.int32)
                for i, (mids, probs, vs) in enumerate(
                    zip(legal_list, pol_list, vis_list)
                ):
                    k = len(mids)
                    legal[i, :k] = mids
                    policy[i, :k] = probs
                    visits[i, :k] = vs
                npz_path = out_dir / f"{tag}.npz"
                tmp = out_dir / f"pending_{tag}.npz"
                np.savez_compressed(
                    tmp,
                    x=x_arr.astype(np.float32),
                    legal=legal,
                    policy=policy,
                    visits=visits,
                    value=vals,
                    raw_value=raw_vals,
                )
                tmp.rename(npz_path)
                plys = np.array([len(r["history"]) for r in rows])
                pass_id = CN_SPEC[lane]["size"] ** 2
                ply_end = CN_SPEC[lane]["ply_end"]
                pass_p = (policy * (legal == pass_id)).sum(1)
                lane_rec[tag] = dict(
                    rows=len(rows),
                    fanout_share=float((top_v <= 1).mean()),
                    median_top_visits=float(np.median(top_v)),
                    mean_conc_x_uniform=float(conc.mean()),
                    val_mean_p0=float(vals[plys % 2 == 0].mean()),
                    val_mean_p1=float(vals[plys % 2 == 1].mean()),
                    midgame_pass_p_mean=float(pass_p[plys < ply_end].mean())
                    if (plys < ply_end).any()
                    else 0.0,
                    npz_sha256=E.sha(npz_path),
                )
            E.write(out_dir / "REGEN165.json", lane_rec)
            recs[lane] = lane_rec
            tr = lane_rec["train"]
            print(
                f"REGEN165 {lane}: fanout={tr['fanout_share']:.3f} med_top={tr['median_top_visits']:.0f} "
                f"conc={tr['mean_conc_x_uniform']:.1f}x val=({tr['val_mean_p0']:+.3f},{tr['val_mean_p1']:+.3f}) "
                f"mid_pass={tr['midgame_pass_p_mean']:.4f}",
                flush=True,
            )
        return recs

    recs, cost = E.invocation_cost(run)
    E.write(
        E.RUN / "regen165" / "REGEN165_SUMMARY.json",
        dict(
            schema="origin165_regen_summary/v1",
            lanes=recs,
            cost=cost,
            producer_sha256=E.sha(__file__),
        ),
    )
    E.write(
        E.RUN / "cost165" / f"regen_cn-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="regen_cn",
            workers=workers,
            cost=cost,
        ),
    )
    print("REGEN165_DONE", json.dumps(cost), flush=True)


def cmd_stage2():
    import torch

    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    out_root = E.RUN / "models165" / "stage2"
    summary = dict(
        schema="origin165_cn_stage2_gpu/v1",
        device=torch.cuda.get_device_name(0),
        lanes={},
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        producer_sha256=E.sha(__file__),
    )
    t0 = time.perf_counter()
    for lane in E.REPAIR_CN2_165:
        tr_raw = load_sparse_npz(E.RUN / "regen165" / lane / "train.npz")
        tr_meta = load_train_rows(lane)
        es_raw = load_sparse_npz(E.RUN / "regen165" / lane / "cal_es.npz")
        es_meta = load_cal_es_rows(lane)
        tr_xd4 = np.load(E.RUN / "d4_cache165" / f"{lane}_train.npz")["x_d4"]
        es_xd4 = np.load(E.RUN / "d4_cache165" / f"{lane}_cal_es.npz")["x_d4"]
        tr_ds, eq_info, sup_tr = build_d4_dataset(
            lane, tr_raw, tr_meta, tr_xd4, stage1_weights=False
        )
        es_ds, _, sup_es = build_d4_dataset(
            lane, es_raw, es_meta, es_xd4, stage1_weights=False, eq_override=eq_info[:2]
        )
        res = train_cn_gpu(
            lane, tr_ds, es_ds, eq_info[2:], out_root / lane, "R2", device
        )
        res["raw_regen_v_parity_means"] = list(eq_info[:2])
        res["suppressed_midgame_pass_rows"] = dict(train=sup_tr, cal_es=sup_es)
        summary["lanes"][lane] = res
        summary["gpu_seconds_total"] += res["gpu_seconds"]
        summary["cpu_seconds_total"] += res["cpu_seconds"]
        bm = res["models"][res["best_model"]]
        print(
            f"STAGE2_165 {lane}: best={res['best_model']} loss={bm['es_loss']:.4f} "
            f"v=({bm['es_v_mean_p0']:+.3f},{bm['es_v_mean_p1']:+.3f}) pass_mid={bm['es_pass_top1_midgame']:.4f} "
            f"gpu={res['gpu_seconds']:.2f}s",
            flush=True,
        )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(out_root / "STAGE2_SUMMARY165.json", summary)
    print(
        "STAGE2_165_DONE",
        round(summary["gpu_seconds_total"], 2),
        "GPU-s",
        round(summary["wall_seconds"], 1),
        "wall-s",
    )


def select_cal_lane(lane):
    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    rows = json.load(
        gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
    )[:128]
    ref = json.load(gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt"))[
        "records"
    ]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    pass_id = CN_SPEC[lane]["size"] ** 2
    ply_end = CN_SPEC[lane]["ply_end"]

    models = [
        ("frozen", str(E.frozen_model(lane))),
        ("origin164", str(E.repaired164_model(lane))),
    ]
    for variant in ("es", "swa"):
        for sd in SEEDS:
            name = f"R2_{variant}_w{WIDTH}_s{sd}"
            models.append(
                (name, str(E.RUN / "models165" / "stage2" / lane / f"{name}.bin"))
            )

    stats = {
        name: dict(reg_eb=[], fanout=[], mid_pass=[], all_pass=[], raw_v0=[], raw_v1=[])
        for name, _ in models
    }
    log_dir = E.RUN / "models165" / "repaired" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / f"{lane}_sel.jsonl")
    try:
        for idx, row in enumerate(rows):
            proxy = ref[idx]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            ply = len(row["history"])
            par = ply % 2
            nat.open(lane, row["history"], features=False)
            for name, mpath in models:
                r = nat.fixed(
                    mpath,
                    32,
                    E.L.stable_seed(
                        "origin161", "frontier161-cal", lane, row["id"], 32
                    ),
                )
                chosen = r["chosen"]["move_id"]
                rep = r["memory"]["origin162"]["decision"]
                stats[name]["reg_eb"].append(proxy["qstar"] - qhat[chosen])
                stats[name]["fanout"].append(1 if rep["top"] <= 1 else 0)
                stats[name]["all_pass"].append(1 if chosen == pass_id else 0)
                if ply < ply_end:
                    stats[name]["mid_pass"].append(1 if chosen == pass_id else 0)
                rv = float(r["root_evaluation"]["value"])
                (stats[name]["raw_v0"] if par == 0 else stats[name]["raw_v1"]).append(
                    rv
                )
            nat.forget()
    finally:
        life = nat.close()

    summary = {}
    for name, s in stats.items():
        summary[name] = dict(
            cal_regret_eb_N32=float(np.mean(s["reg_eb"])),
            cal_fanout_N32=float(np.mean(s["fanout"])),
            cal_midgame_pass_rate=float(np.mean(s["mid_pass"]))
            if s["mid_pass"]
            else 0.0,
            cal_all_pass_rate=float(np.mean(s["all_pass"])),
            cal_raw_v_p0=float(np.mean(s["raw_v0"])),
            cal_raw_v_p1=float(np.mean(s["raw_v1"])),
        )
    cands = [name for name, _ in models if name.startswith("R2_")]
    winner = min(
        cands,
        key=lambda k: (
            round(
                summary[k]["cal_regret_eb_N32"]
                + 0.02 * max(0.0, summary[k]["cal_midgame_pass_rate"] - 0.03),
                6,
            ),
            summary[k]["cal_midgame_pass_rate"],
            summary[k]["cal_fanout_N32"],
        ),
    )
    src = E.RUN / "models165" / "stage2" / lane / f"{winner}.bin"
    dst = E.RUN / "models165" / "repaired" / f"{lane}.bin"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    ident = E.model_identity(dst)
    print(
        f"SELECT_CAL165 {lane}: winner={winner} reg_eb={summary[winner]['cal_regret_eb_N32']:.4f} "
        f"(o164={summary['origin164']['cal_regret_eb_N32']:.4f}, frz={summary['frozen']['cal_regret_eb_N32']:.4f}) "
        f"mid_pass={summary[winner]['cal_midgame_pass_rate']:.4f} (o164={summary['origin164']['cal_midgame_pass_rate']:.4f}) "
        f"fanout={summary[winner]['cal_fanout_N32']:.3f} "
        f"v=({summary[winner]['cal_raw_v_p0']:+.3f},{summary[winner]['cal_raw_v_p1']:+.3f})",
        flush=True,
    )
    return dict(
        lane=lane,
        winner=winner,
        deployed_path=str(dst),
        deployed_sha256=ident["sha256"],
        deployed_bytes=ident["bytes"],
        candidates=summary,
        life=life,
    )


def cmd_select_cal():
    def run():
        out_dir = E.RUN / "models165" / "repaired"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Copy all 14 inherited Origin164 repaired checkpoints and verify exact SHA-256 parity (I8)
        inherited_shas = {}
        for l in E.REPAIR14_INHERITED164:
            src = E.RUN164 / "models164" / "repaired" / f"{l}.bin"
            dst = out_dir / f"{l}.bin"
            shutil.copyfile(src, dst)
            s_sha, d_sha = E.sha(src), E.sha(dst)
            assert s_sha == d_sha, (l, s_sha, d_sha)
            inherited_shas[l] = d_sha
        recs = [select_cal_lane(l) for l in E.REPAIR_CN2_165]
        return recs, inherited_shas

    (recs, inherited_shas), cost = E.invocation_cost(run)
    rep16_shas = {
        l: E.sha(E.RUN / "models165" / "repaired" / f"{l}.bin") for l in E.REPAIR16
    }
    out = dict(
        schema="origin165_cn_repair_selection/v1",
        selection_scope="cal 0..127 only at N=32 under QUARTZ165_V5_EB=1; zero test-root access",
        lanes={r["lane"]: r for r in recs},
        inherited_repair14_sha256=inherited_shas,
        repair16_deployed_sha256=rep16_shas,
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "models165" / "repaired" / "REPAIR165_SELECT.json", out)
    E.write(
        E.RUN / "cost165" / f"select_cal_cn-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="select_cal_cn",
            workers=1,
            cost=cost,
        ),
    )
    print("SELECT_CAL165_DONE", len(rep16_shas), json.dumps(cost), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "cmd", choices=("d4_cache", "stage1", "regen", "stage2", "select_cal")
    )
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.cmd == "d4_cache":
        cmd_d4_cache(a.workers)
    elif a.cmd == "stage1":
        cmd_stage1()
    elif a.cmd == "regen":
        cmd_regen(a.workers)
    elif a.cmd == "stage2":
        cmd_stage2()
    else:
        cmd_select_cal()


if __name__ == "__main__":
    main()
