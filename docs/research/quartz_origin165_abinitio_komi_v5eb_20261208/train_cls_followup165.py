#!/usr/bin/env python3
"""Origin165 C03 CLS follow-up (NEXT165 §2.3): verify repaired go9_cn flips CLS SmallNN w8/w16 > 0.50."""

import math
import shutil
import struct
import time
from pathlib import Path

import numpy as np

import engine165 as E
from repair_cn165 import (
    BATCH,
    DELTA_PASS,
    EPOCHS,
    ES_EVERY,
    LAMBDA_PASS,
    LAMBDA_SIDE,
    LR,
    NAMES,
    NEG,
    SAM_RHO,
    SEEDS,
    SWA_START,
    WD,
    actions_of,
    build_d4_dataset,
    concat_sparse,
    load_cal_es_rows,
    load_sparse_npz,
    load_train_rows,
    write_qz139,
)

BETA_EVB = 0.5


def compute_evb_weights(data, teacher_path):
    raw = Path(teacher_path).read_bytes()
    in_d, hid_d, n_act = struct.unpack_from("<III", raw, 8)
    off = 20

    def rd(cnt):
        nonlocal off
        arr = np.frombuffer(raw, dtype=np.float32, count=cnt, offset=off).astype(
            np.float64
        )
        off += 4 * cnt
        return arr

    w1 = rd(hid_d * in_d).reshape(hid_d, in_d)
    b1 = rd(hid_d)
    wp = rd(n_act * hid_d).reshape(n_act, hid_d)
    bp = rd(n_act)
    x = data["x"].astype(np.float64)
    z = np.maximum(0.0, x @ w1.T + b1)
    logits = z @ wp.T + bp
    ok = data["legal"] >= 0
    g = np.where(
        ok, np.take_along_axis(logits, np.where(ok, data["legal"], 0), 1), -1e30
    )
    g -= g.max(1, keepdims=True)
    ep = np.where(ok, np.exp(g), 0.0)
    prior = ep / np.maximum(ep.sum(1, keepdims=True), 1e-12)
    P = data["P"].astype(np.float64)
    kl = np.where(
        P > 1e-12,
        P * (np.log(np.maximum(P, 1e-12)) - np.log(np.maximum(prior, 1e-12))),
        0.0,
    ).sum(1)
    return np.clip(1.0 + BETA_EVB * kl, 0.5, 3.0).astype(np.float32)


def train_cls_gpu(
    lane, width, regime, tr_ds, es_ds, eq_means, use_barrier, out_dir, device
):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    actions = actions_of(lane)
    pass_id = actions - 1
    mu0, mu1 = eq_means
    m = len(SEEDS)
    shapes = dict(
        w1=(width, 256),
        b1=(width,),
        wp=(actions, width),
        bp=(actions,),
        wv=(width,),
        bv=(),
    )
    fans = dict(w1=256, b1=256, wp=width, bp=width, wv=width, bv=width)
    stacked = {k: [] for k in NAMES}
    for sd in SEEDS:
        g = torch.Generator().manual_seed(int(sd) * 1009 + width)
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

    def to_sp(ds):
        legal = torch.tensor(ds["legal"], device=device, dtype=torch.long)
        ok = legal >= 0
        return dict(
            n=legal.shape[0],
            x=torch.tensor(ds["x"], device=device, dtype=torch.float32),
            legal_s=torch.where(ok, legal, torch.zeros_like(legal)),
            ok=ok,
            is_board=ok & (legal != pass_id),
            P=torch.tensor(ds["P"], device=device, dtype=torch.float32),
            V=torch.tensor(ds["V"], device=device, dtype=torch.float32),
            W=torch.tensor(ds["W"], device=device, dtype=torch.float32),
            parity=torch.tensor(ds["parity"], device=device, dtype=torch.long),
            midgame=torch.tensor(ds["midgame"], device=device, dtype=torch.float32),
        )

    tr = to_sp(tr_ds)
    es = to_sp(es_ds)

    def fwd(p, x):
        z = torch.relu(torch.einsum("mbd,mhd->mbh", x, p["w1"]) + p["b1"][:, None, :])
        logits = torch.einsum("mbh,mah->mba", z, p["wp"]) + p["bp"][:, None, :]
        val = torch.tanh(torch.einsum("mbh,mh->mb", z, p["wv"]) + p["bv"][:, None])
        return logits, val

    def eval_sp(p, sp):
        with torch.no_grad():
            logits, val = fwd(p, sp["x"].expand(m, -1, -1))
            g = logits.gather(-1, sp["legal_s"].expand(m, -1, -1)).masked_fill(
                ~sp["ok"][None], NEG
            )
            lp = torch.log_softmax(g, -1)
            ce = -(sp["P"][None] * lp).sum(-1).mean(1)
            mse = ((val - sp["V"][None]) ** 2).mean(1)
            loss = ce + mse
            if use_barrier:
                m0 = (sp["parity"] == 0).float()
                m1 = (sp["parity"] == 1).float()
                v0 = (val * m0[None]).sum(1) / m0.sum().clamp_min(1.0)
                v1 = (val * m1[None]).sum(1) / m1.sum().clamp_min(1.0)
                l_pass = logits[:, :, pass_id]
                max_b = (
                    logits.gather(-1, sp["legal_s"].expand(m, -1, -1))
                    .masked_fill(~sp["is_board"][None], NEG)
                    .max(-1)
                    .values
                )
                loss = (
                    loss
                    + LAMBDA_SIDE * ((v0 - mu0) ** 2 + (v1 - mu1) ** 2)
                    + LAMBDA_PASS
                    * (
                        sp["midgame"][None]
                        * torch.relu(l_pass - max_b + DELTA_PASS) ** 2
                    ).mean(1)
                )
            return dict(loss=loss.double(), ce=ce.double(), mse=mse.double())

    opt = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=WD)
    n_tr = tr["n"]
    steps_per_ep = math.ceil(n_tr / BATCH)
    total_steps = EPOCHS * steps_per_ep
    gens = [
        torch.Generator().manual_seed(int(sd) * 7919 + width * 31 + 17) for sd in SEEDS
    ]

    ev0, ev1 = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    torch.cuda.synchronize()
    cpu0 = time.process_time()
    ev0.record()
    best = None
    step = 0
    for ep in range(1, EPOCHS + 1):
        perms = torch.stack([torch.randperm(n_tr, generator=g) for g in gens]).to(
            device
        )
        for k in range(steps_per_ep):
            idx = perms[:, k * BATCH : (k + 1) * BATCH]
            logits, val = fwd(params, tr["x"][idx])
            g = logits.gather(-1, tr["legal_s"][idx]).masked_fill(~tr["ok"][idx], NEG)
            lp = torch.log_softmax(g, -1)
            ce = -(tr["W"][idx] * (tr["P"][idx] * lp).sum(-1)).mean(1)
            mse = ((val - tr["V"][idx]) ** 2).mean(1)
            loss = ce + mse
            if use_barrier:
                par = tr["parity"][idx]
                m0, m1 = (par == 0).float(), (par == 1).float()
                v0 = (val * m0).sum(1) / m0.sum(1).clamp_min(1.0)
                v1 = (val * m1).sum(1) / m1.sum(1).clamp_min(1.0)
                l_pass = logits[:, :, pass_id]
                max_b = (
                    logits.gather(-1, tr["legal_s"][idx])
                    .masked_fill(~tr["is_board"][idx], NEG)
                    .max(-1)
                    .values
                )
                loss = (
                    loss
                    + LAMBDA_SIDE * ((v0 - mu0) ** 2 + (v1 - mu1) ** 2)
                    + LAMBDA_PASS
                    * (
                        tr["midgame"][idx]
                        * torch.relu(l_pass - max_b + DELTA_PASS) ** 2
                    ).mean(1)
                )
            lr_now = LR * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            step += 1
        if ep % ES_EVERY == 0:
            cur = {k: v.detach() for k, v in params.items()}
            em = eval_sp(cur, es)
            if best is None:
                best = dict(
                    loss=em["loss"].clone(),
                    params={k: v.clone() for k, v in cur.items()},
                )
            else:
                better = em["loss"] < best["loss"]
                best["loss"] = torch.where(better, em["loss"], best["loss"])
                for k, v in cur.items():
                    best["params"][k] = torch.where(
                        better.view((m,) + (1,) * (v.dim() - 1)), v, best["params"][k]
                    )
    ev1.record()
    torch.cuda.synchronize()
    gpu_s = ev0.elapsed_time(ev1) / 1000.0
    cpu_s = time.process_time() - cpu0

    bi = int(best["loss"].argmin().item())
    out_dir.mkdir(parents=True, exist_ok=True)
    take = dict(
        w1=best["params"]["w1"][bi],
        b1=best["params"]["b1"][bi],
        wp=best["params"]["wp"][bi],
        bp=best["params"]["bp"][bi],
        wv=best["params"]["wv"][bi],
        bv=best["params"]["bv"][bi].reshape(1),
    )
    dst = out_dir / f"{lane}.bin"
    ident = write_qz139(dst, width, actions, take)
    return dict(
        lane=lane,
        width=width,
        regime=regime,
        best_seed=int(SEEDS[bi]),
        es_loss=float(best["loss"][bi].item()),
        sha256=ident["sha256"],
        gpu_seconds=gpu_s,
        cpu_seconds=cpu_s,
    )


def main():
    import torch

    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    lane = "go9_cn"
    tr_meta = load_train_rows(lane)
    es_meta = load_cal_es_rows(lane)
    tr_xd4 = np.load(E.RUN / "d4_cache165" / f"{lane}_train.npz")["x_d4"]
    es_xd4 = np.load(E.RUN / "d4_cache165" / f"{lane}_cal_es.npz")["x_d4"]

    # Frozen teacher regime (plain unflipped OUT159/160)
    frz_tr_raw = concat_sparse(
        [
            load_sparse_npz(E.OUT159 / "data" / lane / "train.npz"),
            load_sparse_npz(E.OUT160 / "data" / lane / "train2.npz"),
        ]
    )
    frz_tr_raw = {k: v[:4096] for k, v in frz_tr_raw.items()}
    frz_es_raw = load_sparse_npz(E.OUT159 / "data" / lane / "calibration.npz", 128, 256)
    frz_tr = dict(
        x=frz_tr_raw["x"],
        legal=frz_tr_raw["legal"],
        P=frz_tr_raw["P"],
        V=frz_tr_raw["V"],
        W=np.ones(len(tr_meta), dtype=np.float32),
        parity=np.array([len(r["history"]) % 2 for r in tr_meta], dtype=np.int64),
        midgame=np.zeros(len(tr_meta), dtype=np.float32),
    )
    frz_es = dict(
        x=frz_es_raw["x"],
        legal=frz_es_raw["legal"],
        P=frz_es_raw["P"],
        V=frz_es_raw["V"],
        W=np.ones(len(es_meta), dtype=np.float32),
        parity=np.array([len(r["history"]) % 2 for r in es_meta], dtype=np.int64),
        midgame=np.zeros(len(es_meta), dtype=np.float32),
    )

    # D4-komi repaired_evb regime
    reg_tr_raw = load_sparse_npz(E.RUN / "regen165" / lane / "train.npz")
    reg_es_raw = load_sparse_npz(E.RUN / "regen165" / lane / "cal_es.npz")
    rep_tr, eq_info, _ = build_d4_dataset(
        lane, reg_tr_raw, tr_meta, tr_xd4, stage1_weights=False
    )
    rep_es, _, _ = build_d4_dataset(
        lane, reg_es_raw, es_meta, es_xd4, stage1_weights=False, eq_override=eq_info[:2]
    )
    eq_means = eq_info[2:]
    evb_w = compute_evb_weights(
        reg_tr_raw, E.RUN / "models165" / "stage1" / lane / "R1_teacher.bin"
    )
    rep_tr["W"] = np.concatenate([evb_w] * 8, axis=0)

    root = E.RUN / "models165" / "cls_followup"
    summary = dict(
        schema="origin165_cls_followup_go9_cn/v1",
        device=torch.cuda.get_device_name(0),
        runs={},
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        producer_sha256=E.sha(__file__),
    )
    t0 = time.perf_counter()
    for width in (8, 16):
        for regime, tr_d, es_d, eq, bar in (
            ("frozen_teacher", frz_tr, frz_es, (0.0, 0.0), False),
            ("repaired_evb", rep_tr, rep_es, eq_means, True),
        ):
            r = train_cls_gpu(
                lane,
                width,
                regime,
                tr_d,
                es_d,
                eq,
                bar,
                root / f"{regime}_w{width}",
                device,
            )
            summary["runs"][f"{regime}_w{width}"] = r
            summary["gpu_seconds_total"] += r["gpu_seconds"]
            summary["cpu_seconds_total"] += r["cpu_seconds"]
            print(
                f"CLS_FOLLOWUP165 {lane} {regime}_w{width}: es_loss={r['es_loss']:.4f} gpu={r['gpu_seconds']:.2f}s",
                flush=True,
            )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(root / "CLS_FOLLOWUP165.json", summary)
    print("CLS_FOLLOWUP165_DONE", round(summary["gpu_seconds_total"], 2), "GPU-s")


if __name__ == "__main__":
    main()
