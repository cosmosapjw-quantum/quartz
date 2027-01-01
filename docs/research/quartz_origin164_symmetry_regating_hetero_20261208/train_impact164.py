#!/usr/bin/env python3
"""Origin164 C04 GPU Small-NN CLS Downstream Training Impact Experiment (R05 Prop R05.1).

Trains 144 fresh compact neural networks on RTX 3070 GPU from identical initializations:
  8 REPAIR8_164 lanes x 2 widths (w8, w16) x 3 seeds x 3 target regimes:
    - frozen_teacher:   original frozen-teacher OUT159/160 targets (unflipped, lambda_side=0)
    - repaired_teacher: 512-visit R1 regenerated targets (colour-flipped + Omok/Renju fiber mask, lambda_side=2.0)
    - repaired_evb:     repaired_teacher + Mattar-Daw EVB KL-surprise weighting clip(1 + 0.5*KL, 0.5, 3.0)

Selects the best seed per (lane, width, regime) strictly on cal_es (cal 128..255, zero test access)
and writes checkpoints to RUN/models164/impact_students/{regime}_w{width}/{lane}.bin.
"""

import gzip
import json
import math
import shutil
import struct
import time
from pathlib import Path

import numpy as np

import engine164 as E
from repair164 import (
    BATCH,
    EPOCHS,
    ES_EVERY,
    LR,
    NAMES,
    NEG,
    SEEDS,
    WD,
    actions_of,
    concat_sparse,
    load_sparse_npz,
    load_train_rows,
    make_flipped_dataset,
)

IMPACT_WIDTHS = (8, 16)
BETA_EVB = 0.5


def compute_evb_weights(lane, data, teacher_path):
    """Mattar-Daw EVB weights w(s) = clip(1 + 0.5 * D_KL(P_regen || prior_teacher), 0.5, 3.0)."""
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


def make_plain_dataset(data, meta_rows):
    n = data["x"].shape[0]
    parity = np.array([len(r["history"]) % 2 for r in meta_rows[:n]], dtype=np.int64)
    return dict(
        x=data["x"].astype(np.float32),
        legal=data["legal"].astype(np.int64),
        P=data["P"].astype(np.float32),
        V=data["V"].astype(np.float32),
        W=np.ones(n, dtype=np.float32),
        parity=parity,
    )


def train_compact_gpu(lane, width, regime, tr_ds, es_ds, lambda_side, out_dir, device):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    actions = actions_of(lane)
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

    def to_split(ds):
        legal = torch.tensor(ds["legal"], device=device, dtype=torch.long)
        ok = legal >= 0
        return dict(
            n=legal.shape[0],
            x=torch.tensor(ds["x"], device=device, dtype=torch.float32),
            legal_s=torch.where(ok, legal, torch.zeros_like(legal)),
            ok=ok,
            P=torch.tensor(ds["P"], device=device, dtype=torch.float32),
            V=torch.tensor(ds["V"], device=device, dtype=torch.float32),
            W=torch.tensor(ds["W"], device=device, dtype=torch.float32),
            parity=torch.tensor(ds["parity"], device=device, dtype=torch.long),
        )

    tr = to_split(tr_ds)
    es = to_split(es_ds)

    def fwd(p, x):
        z = torch.relu(torch.einsum("mbd,mhd->mbh", x, p["w1"]) + p["b1"][:, None, :])
        logits = torch.einsum("mbh,mah->mba", z, p["wp"]) + p["bp"][:, None, :]
        val = torch.tanh(torch.einsum("mbh,mh->mb", z, p["wv"]) + p["bv"][:, None])
        return logits, val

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
            side = lambda_side * (v0**2 + v1**2)
            return dict(
                loss=(ce + mse + side).double(),
                ce=ce.double(),
                mse=mse.double(),
                v0=v0.double(),
                v1=v1.double(),
            )

    opt = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=WD)
    n_tr = tr["n"]
    steps_per_ep = math.ceil(n_tr / BATCH)
    total_steps = EPOCHS * steps_per_ep
    gens = [
        torch.Generator().manual_seed(int(sd) * 7919 + width * 31 + 11) for sd in SEEDS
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
            logits, val = fwd(params, tr["x"][idx])
            g = logits.gather(-1, tr["legal_s"][idx]).masked_fill(~tr["ok"][idx], NEG)
            lp = torch.log_softmax(g, -1)
            ce = -(tr["W"][idx] * (tr["P"][idx] * lp).sum(-1)).mean(1)
            mse = ((val - tr["V"][idx]) ** 2).mean(1)
            par = tr["parity"][idx]
            m0 = (par == 0).float()
            m1 = (par == 1).float()
            v0 = (val * m0).sum(1) / m0.sum(1).clamp_min(1.0)
            v1 = (val * m1).sum(1) / m1.sum(1).clamp_min(1.0)
            loss = ce + mse + lambda_side * (v0**2 + v1**2)
            lr_now = LR * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            step += 1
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

    ev_end.record()
    torch.cuda.synchronize()
    gpu_s = ev_start.elapsed_time(ev_end) / 1000.0
    cpu_s = time.process_time() - cpu0

    em = eval_split(best["params"], es)
    seed_recs = {}
    seed_dir = out_dir / "seeds" / f"{regime}_w{width}" / lane
    seed_dir.mkdir(parents=True, exist_ok=True)
    for i, sd in enumerate(SEEDS):
        take = dict(
            w1=best["params"]["w1"][i],
            b1=best["params"]["b1"][i],
            wp=best["params"]["wp"][i],
            bp=best["params"]["bp"][i],
            wv=best["params"]["wv"][i],
            bv=best["params"]["bv"][i].reshape(1),
        )
        raw = (
            b"QZ139MLP"
            + struct.pack("<III", 256, width, actions)
            + b"".join(
                np.ascontiguousarray(
                    take[k].detach().cpu().numpy().astype("<f4")
                ).tobytes()
                for k in NAMES
            )
        )
        p = seed_dir / f"s{sd}.bin"
        p.write_bytes(raw)
        ident = E.model_identity(p)
        seed_recs[str(sd)] = dict(
            seed=int(sd),
            best_epoch=int(best["epoch"][i].item()),
            es_loss=float(em["loss"][i].item()),
            es_ce=float(em["ce"][i].item()),
            es_mse=float(em["mse"][i].item()),
            es_v0=float(em["v0"][i].item()),
            es_v1=float(em["v1"][i].item()),
            sha256=ident["sha256"],
            bytes=ident["bytes"],
        )
    best_sd = min(seed_recs, key=lambda s: seed_recs[s]["es_loss"])
    deploy_dir = out_dir / f"{regime}_w{width}"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    deploy_p = deploy_dir / f"{lane}.bin"
    shutil.copyfile(seed_dir / f"s{best_sd}.bin", deploy_p)
    return dict(
        best_seed=int(best_sd),
        deployed_sha256=E.sha(deploy_p),
        es_loss=seed_recs[best_sd]["es_loss"],
        es_ce=seed_recs[best_sd]["es_ce"],
        es_v0=seed_recs[best_sd]["es_v0"],
        es_v1=seed_recs[best_sd]["es_v1"],
        seeds=seed_recs,
        gpu_seconds=gpu_s,
        cpu_seconds=cpu_s,
    )


def main():
    import torch

    assert torch.cuda.is_available(), "CUDA required for train_impact164"
    device = torch.device("cuda:0")
    out_dir = E.RUN / "models164" / "impact_students"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        schema="origin164_cls_smallnn_train/v1",
        device=torch.cuda.get_device_name(0),
        widths=list(IMPACT_WIDTHS),
        regimes=["frozen_teacher", "repaired_teacher", "repaired_evb"],
        total_models_trained=0,
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        lanes={},
        producer_sha256=E.sha(__file__),
    )
    t0 = time.perf_counter()
    for lane in E.REPAIR8_164:
        tr_meta = load_train_rows(lane)[:4096]
        es_meta = json.load(
            gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )[128:256]
        # Regime A: original frozen-teacher targets
        f_tr_raw = concat_sparse(
            [
                load_sparse_npz(E.OUT159 / "data" / lane / "train.npz"),
                load_sparse_npz(E.OUT160 / "data" / lane / "train2.npz"),
            ]
        )
        f_tr_raw = {k: v[:4096] for k, v in f_tr_raw.items()}
        f_es_raw = load_sparse_npz(
            E.OUT159 / "data" / lane / "calibration.npz", 128, 256
        )
        ds_frozen_tr = make_plain_dataset(f_tr_raw, tr_meta)
        ds_frozen_es = make_plain_dataset(f_es_raw, es_meta)
        # Regime B & C: 512-visit R1 regenerated targets
        r_tr_raw = load_sparse_npz(E.RUN / "regen164" / lane / "train.npz")
        r_es_raw = load_sparse_npz(E.RUN / "regen164" / lane / "cal_es.npz")
        ds_rep_tr, mean_p, _ = make_flipped_dataset(
            lane, r_tr_raw, tr_meta, stage1_weights=False
        )
        ds_rep_es, _, _ = make_flipped_dataset(
            lane, r_es_raw, es_meta, stage1_weights=False, mean_p_override=mean_p
        )
        # EVB weights computed against R1_teacher prior
        w_evb = compute_evb_weights(
            lane, r_tr_raw, E.RUN / "models164" / "stage1" / lane / "R1_teacher.bin"
        )
        ds_evb_tr = dict(ds_rep_tr, W=np.concatenate([w_evb, w_evb], axis=0))

        lane_rec = {}
        for w in IMPACT_WIDTHS:
            for regime, tr_d, es_d, lam in (
                ("frozen_teacher", ds_frozen_tr, ds_frozen_es, 0.0),
                ("repaired_teacher", ds_rep_tr, ds_rep_es, 2.0),
                ("repaired_evb", ds_evb_tr, ds_rep_es, 2.0),
            ):
                r = train_compact_gpu(lane, w, regime, tr_d, es_d, lam, out_dir, device)
                lane_rec[f"{regime}_w{w}"] = r
                summary["total_models_trained"] += len(SEEDS)
                summary["gpu_seconds_total"] += r["gpu_seconds"]
                summary["cpu_seconds_total"] += r["cpu_seconds"]
        summary["lanes"][lane] = lane_rec
        print(
            f"IMPACT164 {lane:15s} w8(froz={lane_rec['frozen_teacher_w8']['es_ce']:.3f}, evb={lane_rec['repaired_evb_w8']['es_ce']:.3f}) "
            f"w16(froz={lane_rec['frozen_teacher_w16']['es_ce']:.3f}, evb={lane_rec['repaired_evb_w16']['es_ce']:.3f})",
            flush=True,
        )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(out_dir / "IMPACT_TRAIN164.json", summary)
    print(
        "IMPACT_TRAIN164_DONE",
        summary["total_models_trained"],
        "models",
        round(summary["gpu_seconds_total"], 2),
        "GPU-s",
        round(summary["wall_seconds"], 1),
        "wall-s",
        flush=True,
    )


if __name__ == "__main__":
    main()
