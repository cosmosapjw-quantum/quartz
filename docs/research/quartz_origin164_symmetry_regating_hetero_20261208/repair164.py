#!/usr/bin/env python3
"""Origin164 C03-C04 GPU network repair, 512-visit target regeneration, and calibration-only selection.

Applies exact colour-flip augmentation (including gomoku7/9), exact Omok/Renju Black-forbidden twin
action masking (R02 Prop R02.1), per-side zero-mean value penalty (lambda=2.0), concentration weighting,
and 512-visit native target regeneration across all 8 REPAIR8_164 lanes.

Subcommands:
  stage1     (GPU, C03) Train 8x3=24 width-32 R1 models -> R1_teacher.bin per lane.
  regen      (CPU, C03) Regenerate 512-visit targets on 4,096 train + 128 cal_es rows per lane.
  stage2     (GPU, C04) Train 8x3=24 width-32 R2 models on colour-flipped + twin-masked regen targets.
  select_cal (CPU, C04) Select R2 winner strictly on cal 0..127 (zero test access) -> RUN/models164/repaired/.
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

import engine164 as E
from probe_symmetry164 import compute_flipped_x, swapped_forbidden_mask

SEEDS = (1595101, 1595103, 1595107)
WIDTH = 32
EPOCHS = 200
BATCH = 256
LR = 3e-3
WD = 1e-4
LAMBDA_SIDE = 2.0
ES_EVERY = 10
NEG = -1e9
NAMES = ("w1", "b1", "wp", "bp", "wv", "bv")


def load_train_rows(lane):
    return json.load(
        gzip.open(E.OUT159 / "data" / lane / "train.rows.json.gz", "rt")
    ) + json.load(gzip.open(E.OUT160 / "data" / lane / "train2.rows.json.gz", "rt"))


def actions_of(lane):
    raw = E.frozen_model(lane).read_bytes()
    _, _, actions = struct.unpack("<III", raw[8:20])
    return int(actions)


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


def make_flipped_dataset(
    lane, data, meta_rows, stage1_weights=False, mean_p_override=None
):
    n = data["x"].shape[0]
    assert len(meta_rows) == n
    x_flip, _, _ = compute_flipped_x(lane, data["x"], meta_rows)
    plys = np.array([len(r["history"]) for r in meta_rows], dtype=np.int32)
    parity = (plys % 2).astype(np.int64)
    legal = data["legal"].copy()
    ok = legal >= 0
    P = data["P"].astype(np.float64).copy()

    # Stage 1 Go early-pass suppression on non-endgame rows where search pass mass is weak
    if stage1_weights and E.family(lane) == "go":
        pass_id = actions_of(lane) - 1
        for i in range(n):
            if plys[i] < 40:
                idx = np.where(legal[i] == pass_id)[0]
                if len(idx) == 1 and P[i, idx[0]] < 0.05:
                    P[i, idx[0]] = 0.0
                    s = P[i, ok[i]].sum()
                    if s > 0:
                        P[i] /= s

    # R02 Prop R02.1: Fiber-projected Black-forbidden masking on colour-flipped twins for Omok/Renju
    legal_flip = legal.copy()
    P_flip = P.copy()
    masked_rows = 0
    if lane in ("gomoku15_omok", "gomoku15_renju"):
        for i in range(n):
            if parity[i] == 1:
                keep, nf = swapped_forbidden_mask(
                    lane, legal[i], meta_rows[i]["history"]
                )
                if nf > 0:
                    drop = ok[i] & (~keep)
                    if drop.any():
                        legal_flip[i, drop] = -1
                        P_flip[i, drop] = 0.0
                        s = P_flip[i, legal_flip[i] >= 0].sum()
                        if s > 1e-12:
                            P_flip[i] /= s
                        else:
                            valid = legal_flip[i] >= 0
                            P_flip[i, valid] = 1.0 / max(1, int(valid.sum()))
                        masked_rows += 1

    if stage1_weights:
        n_leg = ok.sum(1).astype(np.float64)
        max_p = P.max(1)
        weights = np.clip(max_p * n_leg / 4.0, 0.25, 4.0).astype(np.float32)
    else:
        weights = np.ones(n, dtype=np.float32)

    V = data["V"].astype(np.float64)
    if mean_p_override is None:
        m0 = float(V[parity == 0].mean()) if (parity == 0).any() else 0.0
        m1 = float(V[parity == 1].mean()) if (parity == 1).any() else 0.0
    else:
        m0, m1 = mean_p_override
    Vc = np.where(parity == 0, V - m0, V - m1).astype(np.float32)

    out = dict(
        x=np.concatenate([data["x"], x_flip], axis=0).astype(np.float32),
        legal=np.concatenate([legal, legal_flip], axis=0).astype(np.int64),
        P=np.concatenate([P, P_flip], axis=0).astype(np.float32),
        V=np.concatenate([Vc, Vc], axis=0).astype(np.float32),
        W=np.concatenate([weights, weights], axis=0).astype(np.float32),
        parity=np.concatenate([parity, 1 - parity], axis=0).astype(np.int64),
    )
    return out, (m0, m1), masked_rows


def train_lane_gpu(lane, tr_ds, es_ds, out_dir, prefix, device):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    actions = actions_of(lane)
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
            m0_mask = (sp["parity"] == 0).float()
            m1_mask = (sp["parity"] == 1).float()
            v0 = (val * m0_mask[None]).sum(1) / m0_mask.sum().clamp_min(1.0)
            v1 = (val * m1_mask[None]).sum(1) / m1_mask.sum().clamp_min(1.0)
            side = LAMBDA_SIDE * (v0**2 + v1**2)
            top_slot = g.argmax(-1)
            top_act = (
                sp["legal_s"]
                .expand(m, -1, -1)
                .gather(-1, top_slot.unsqueeze(-1))
                .squeeze(-1)
            )
            pass_share = (
                (top_act == (actions - 1)).float().mean(1)
                if E.family(lane) == "go"
                else torch.zeros(m, device=device)
            )
            return dict(
                loss=(ce + mse + side).double(),
                ce=ce.double(),
                mse=mse.double(),
                v0=v0.double(),
                v1=v1.double(),
                pass_share=pass_share.double(),
            )

    opt = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=WD)
    n_tr = tr["n"]
    steps_per_ep = math.ceil(n_tr / BATCH)
    total_steps = EPOCHS * steps_per_ep
    gens = [
        torch.Generator().manual_seed(int(sd) * 7919 + WIDTH * 31 + 5) for sd in SEEDS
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
            loss = ce + mse + LAMBDA_SIDE * (v0**2 + v1**2)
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

    out_dir.mkdir(parents=True, exist_ok=True)
    es_metrics = eval_split(best["params"], es)
    models_rec = {}
    for i, sd in enumerate(SEEDS):
        name = f"{prefix}_w{WIDTH}_s{sd}"
        take = dict(
            w1=best["params"]["w1"][i],
            b1=best["params"]["b1"][i],
            wp=best["params"]["wp"][i],
            bp=best["params"]["bp"][i],
            wv=best["params"]["wv"][i],
            bv=best["params"]["bv"][i].reshape(1),
        )
        for k, t in take.items():
            assert torch.isfinite(t).all(), (lane, name, k)
        raw = (
            b"QZ139MLP"
            + struct.pack("<III", 256, WIDTH, actions)
            + b"".join(
                np.ascontiguousarray(
                    take[k].detach().cpu().numpy().astype("<f4")
                ).tobytes()
                for k in NAMES
            )
        )
        p = out_dir / f"{name}.bin"
        p.write_bytes(raw)
        ident = E.model_identity(p)
        models_rec[name] = dict(
            seed=int(sd),
            width=WIDTH,
            best_epoch=int(best["epoch"][i].item()),
            es_loss=float(es_metrics["loss"][i].item()),
            es_ce=float(es_metrics["ce"][i].item()),
            es_mse=float(es_metrics["mse"][i].item()),
            es_v_mean_p0=float(es_metrics["v0"][i].item()),
            es_v_mean_p1=float(es_metrics["v1"][i].item()),
            es_pass_top1=float(es_metrics["pass_share"][i].item()),
            sha256=ident["sha256"],
            bytes=ident["bytes"],
        )
    best_name = min(models_rec, key=lambda k: models_rec[k]["es_loss"])
    return dict(
        lane=lane,
        actions=actions,
        best_model=best_name,
        models=models_rec,
        gpu_seconds=gpu_s,
        cpu_seconds=cpu_s,
    )


def cmd_stage1():
    import torch

    assert torch.cuda.is_available(), "CUDA required for stage1"
    device = torch.device("cuda:0")
    out_root = E.RUN / "models164" / "stage1"
    summary = dict(
        schema="origin164_stage1_gpu/v1",
        device=torch.cuda.get_device_name(0),
        lanes={},
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        producer_sha256=E.sha(__file__),
    )
    t0 = time.perf_counter()
    for lane in E.REPAIR8_164:
        tr_raw = concat_sparse(
            [
                load_sparse_npz(E.OUT159 / "data" / lane / "train.npz"),
                load_sparse_npz(E.OUT160 / "data" / lane / "train2.npz"),
            ]
        )
        tr_raw = {k: v[:4096] for k, v in tr_raw.items()}
        tr_meta = load_train_rows(lane)[:4096]
        es_raw = load_sparse_npz(E.OUT159 / "data" / lane / "calibration.npz", 128, 256)
        es_meta = json.load(
            gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )[128:256]
        tr_ds, mean_p, masked_tr = make_flipped_dataset(
            lane, tr_raw, tr_meta, stage1_weights=True
        )
        es_ds, _, masked_es = make_flipped_dataset(
            lane, es_raw, es_meta, stage1_weights=False, mean_p_override=mean_p
        )
        res = train_lane_gpu(lane, tr_ds, es_ds, out_root / lane, "R1", device)
        res["train_v_parity_means"] = list(mean_p)
        res["twin_masked_rows"] = dict(train=masked_tr, cal_es=masked_es)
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
            f"STAGE1_164 {lane}: best={res['best_model']} ep={bm['best_epoch']} loss={bm['es_loss']:.4f} "
            f"v=({bm['es_v_mean_p0']:+.3f},{bm['es_v_mean_p1']:+.3f}) masked={masked_tr} "
            f"gpu={res['gpu_seconds']:.2f}s",
            flush=True,
        )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(out_root / "STAGE1_SUMMARY164.json", summary)
    print(
        "STAGE1_164_DONE",
        round(summary["gpu_seconds_total"], 2),
        "GPU-s",
        round(summary["wall_seconds"], 1),
        "wall-s",
    )


def regen_lane(lane):
    out_dir = E.RUN / "regen164" / lane
    meta_out = out_dir / "REGEN164.json"
    if meta_out.exists():
        return E.read(meta_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    E.protocol_log("lifetime")
    b164_sha = E.read(E.RUN / "native164" / "BUILD164.json")["sha256"]
    E.bind_binary(
        E.BINARY164,
        b164_sha,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1", "QUARTZ163_TT_REUSE": "1"},
    )
    teacher = str(E.RUN / "models164" / "stage1" / lane / "R1_teacher.bin")
    tr_raw = concat_sparse(
        [
            load_sparse_npz(E.OUT159 / "data" / lane / "train.npz"),
            load_sparse_npz(E.OUT160 / "data" / lane / "train2.npz"),
        ]
    )
    tr_x = tr_raw["x"][:4096]
    tr_meta = load_train_rows(lane)[:4096]
    es_raw = load_sparse_npz(E.OUT159 / "data" / lane / "calibration.npz", 128, 256)
    es_x = es_raw["x"]
    es_meta = json.load(
        gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
    )[128:256]

    def run_split(tag, x_arr, rows):
        native = E.Native(out_dir / f"{tag}.jsonl")
        legal_list, pol_list, vis_list = [], [], []
        vals = np.zeros(len(rows), dtype=np.float32)
        raw_vals = np.zeros(len(rows), dtype=np.float32)
        top_v = np.zeros(len(rows), dtype=np.int32)
        conc = np.zeros(len(rows), dtype=np.float32)
        try:
            for i, row in enumerate(rows):
                native.open(lane, row["history"], features=False)
                r = native.fixed(
                    teacher, 512, E.seed("regen164", lane, tag, row["id"]), scores=True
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
                native.forget()
        finally:
            life = native.close()
        max_l = max(len(m) for m in legal_list)
        legal = np.full((len(rows), max_l), -1, dtype=np.int32)
        policy = np.zeros((len(rows), max_l), dtype=np.float32)
        visits = np.zeros((len(rows), max_l), dtype=np.int32)
        for i, (mids, probs, vs) in enumerate(zip(legal_list, pol_list, vis_list)):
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
        return dict(
            rows=len(rows),
            fanout_share=float((top_v <= 1).mean()),
            median_top_visits=float(np.median(top_v)),
            mean_conc_x_uniform=float(conc.mean()),
            val_mean_p0=float(vals[plys % 2 == 0].mean()),
            val_mean_p1=float(vals[plys % 2 == 1].mean()),
            raw_val_mean_p0=float(raw_vals[plys % 2 == 0].mean()),
            raw_val_mean_p1=float(raw_vals[plys % 2 == 1].mean()),
            npz_sha256=E.sha(npz_path),
            life=life,
        )

    cpu0 = time.process_time_ns()
    tr_s = run_split("train", tr_x, tr_meta)
    es_s = run_split("cal_es", es_x, es_meta)
    rec = dict(
        schema="origin164_regen_lane/v1",
        lane=lane,
        teacher_sha256=E.sha(teacher),
        train=tr_s,
        cal_es=es_s,
        allin_cpu_ns=(time.process_time_ns() - cpu0)
        + tr_s["life"]["cpu_ns"]
        + es_s["life"]["cpu_ns"],
        producer_sha256=E.sha(__file__),
    )
    E.write(meta_out, rec)
    print(
        f"REGEN164 {lane}: fanout={tr_s['fanout_share']:.3f} med_top={tr_s['median_top_visits']:.0f} "
        f"conc={tr_s['mean_conc_x_uniform']:.1f}x val=({tr_s['val_mean_p0']:+.3f},{tr_s['val_mean_p1']:+.3f})",
        flush=True,
    )
    return rec


def cmd_regen(workers):
    order = sorted(
        E.REPAIR8_164, key=lambda l: -(3 if "15" in l else (2 if "13" in l else 1))
    )

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx
        ) as pool:
            return list(pool.map(regen_lane, order))

    recs, cost = E.invocation_cost(run)
    summary = dict(
        schema="origin164_regen_summary/v1",
        lanes={r["lane"]: r for r in recs},
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "regen164" / "REGEN164_SUMMARY.json", summary)
    E.write(
        E.RUN / "cost164" / f"regen-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin164_command_cost/v1",
            command="regen",
            workers=workers,
            cost=cost,
        ),
    )
    print("REGEN164_DONE", json.dumps(cost), flush=True)


def cmd_stage2():
    import torch

    assert torch.cuda.is_available(), "CUDA required for stage2"
    device = torch.device("cuda:0")
    out_root = E.RUN / "models164" / "stage2"
    summary = dict(
        schema="origin164_stage2_gpu/v1",
        device=torch.cuda.get_device_name(0),
        lanes={},
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        producer_sha256=E.sha(__file__),
    )
    t0 = time.perf_counter()
    for lane in E.REPAIR8_164:
        tr_raw = load_sparse_npz(E.RUN / "regen164" / lane / "train.npz")
        tr_meta = load_train_rows(lane)[:4096]
        es_raw = load_sparse_npz(E.RUN / "regen164" / lane / "cal_es.npz")
        es_meta = json.load(
            gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )[128:256]
        tr_ds, mean_p, masked_tr = make_flipped_dataset(
            lane, tr_raw, tr_meta, stage1_weights=False
        )
        es_ds, _, masked_es = make_flipped_dataset(
            lane, es_raw, es_meta, stage1_weights=False, mean_p_override=mean_p
        )
        res = train_lane_gpu(lane, tr_ds, es_ds, out_root / lane, "R2", device)
        res["regen_v_parity_means"] = list(mean_p)
        res["twin_masked_rows"] = dict(train=masked_tr, cal_es=masked_es)
        summary["lanes"][lane] = res
        summary["gpu_seconds_total"] += res["gpu_seconds"]
        summary["cpu_seconds_total"] += res["cpu_seconds"]
        bm = res["models"][res["best_model"]]
        print(
            f"STAGE2_164 {lane}: best_es={res['best_model']} ep={bm['best_epoch']} loss={bm['es_loss']:.4f} "
            f"v=({bm['es_v_mean_p0']:+.3f},{bm['es_v_mean_p1']:+.3f}) pass={bm['es_pass_top1']:.3f} "
            f"gpu={res['gpu_seconds']:.2f}s",
            flush=True,
        )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(out_root / "STAGE2_SUMMARY164.json", summary)
    print(
        "STAGE2_164_DONE",
        round(summary["gpu_seconds_total"], 2),
        "GPU-s",
        round(summary["wall_seconds"], 1),
        "wall-s",
    )


def select_cal_lane(lane):
    E.protocol_log("lifetime")
    b164_sha = E.read(E.RUN / "native164" / "BUILD164.json")["sha256"]
    E.bind_binary(
        E.BINARY164,
        b164_sha,
        kernel="transposed",
        extra_env={
            "QUARTZ161_V2": "1",
            "QUARTZ163_TT_REUSE": "1",
            "QUARTZ162_TIE": "last",
        },
    )
    rows = json.load(
        gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
    )[:128]
    ref = json.load(gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt"))[
        "records"
    ]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    models = [("frozen", str(E.frozen_model(lane)))]
    for sd in SEEDS:
        name = f"R2_w{WIDTH}_s{sd}"
        models.append(
            (name, str(E.RUN / "models164" / "stage2" / lane / f"{name}.bin"))
        )
    stats = {
        name: dict(reg_hyb=[], reg_last=[], fanout=[], raw_v0=[], raw_v1=[])
        for name, _ in models
    }
    native = E.Native(E.RUN / "models164" / "repaired" / "logs" / f"{lane}_sel.jsonl")
    cpu0 = time.process_time_ns()
    try:
        for idx, row in enumerate(rows):
            proxy = ref[idx]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            par = len(row["history"]) % 2
            native.open(lane, row["history"], features=False)
            for name, mpath in models:
                r = native.fixed(
                    mpath,
                    32,
                    E.L.stable_seed(
                        "origin161", "frontier161-cal", lane, row["id"], 32
                    ),
                )
                rep = r["memory"]["origin162"]["decision"]
                ov = rep["overridden"]
                m_last = rep["native"] if ov else rep["last"]
                m_hyb = rep["native"] if ov else rep["hybrid"]
                stats[name]["reg_last"].append(proxy["qstar"] - qhat[m_last])
                stats[name]["reg_hyb"].append(proxy["qstar"] - qhat[m_hyb])
                stats[name]["fanout"].append(1 if rep["top"] <= 1 else 0)
                rv = float(r["root_evaluation"]["value"])
                (stats[name]["raw_v0"] if par == 0 else stats[name]["raw_v1"]).append(
                    rv
                )
            native.forget()
    finally:
        life = native.close()
    summary = {}
    for name, s in stats.items():
        summary[name] = dict(
            cal_regret_hybrid_N32=float(np.mean(s["reg_hyb"])),
            cal_regret_last_N32=float(np.mean(s["reg_last"])),
            cal_fanout_N32=float(np.mean(s["fanout"])),
            cal_raw_v_p0=float(np.mean(s["raw_v0"])),
            cal_raw_v_p1=float(np.mean(s["raw_v1"])),
        )
    cands = [f"R2_w{WIDTH}_s{sd}" for sd in SEEDS]
    winner = min(
        cands,
        key=lambda k: (
            round(summary[k]["cal_regret_hybrid_N32"], 6),
            summary[k]["cal_fanout_N32"],
        ),
    )
    src = E.RUN / "models164" / "stage2" / lane / f"{winner}.bin"
    dst = E.RUN / "models164" / "repaired" / f"{lane}.bin"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    ident = E.model_identity(dst)
    print(
        f"SELECT_CAL164 {lane}: winner={winner} reg_hyb={summary[winner]['cal_regret_hybrid_N32']:.4f} "
        f"(frozen={summary['frozen']['cal_regret_hybrid_N32']:.4f}) "
        f"fanout={summary[winner]['cal_fanout_N32']:.3f} (frozen={summary['frozen']['cal_fanout_N32']:.3f}) "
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
        allin_cpu_ns=(time.process_time_ns() - cpu0) + life["cpu_ns"],
        life=life,
    )


def cmd_select_cal(workers):
    (E.RUN / "models164" / "repaired" / "logs").mkdir(parents=True, exist_ok=True)

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx
        ) as pool:
            return list(pool.map(select_cal_lane, list(E.REPAIR8_164)))

    recs, cost = E.invocation_cost(run)
    # Verify all 16 repaired models exist in RUN/models164/repaired/
    rep16_shas = {
        l: E.sha(E.RUN / "models164" / "repaired" / f"{l}.bin") for l in E.REPAIR16
    }
    out = dict(
        schema="origin164_repair_selection/v1",
        selection_scope="cal 0-127 only at N=32 under V4_hybrid; zero test-root access",
        lanes={r["lane"]: r for r in recs},
        repair16_deployed_sha256=rep16_shas,
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "models164" / "repaired" / "REPAIR164_SELECT.json", out)
    E.write(
        E.RUN / "cost164" / f"select_cal-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin164_command_cost/v1",
            command="select_cal",
            workers=workers,
            cost=cost,
        ),
    )
    print("SELECT_CAL164_DONE", len(rep16_shas), json.dumps(cost), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("stage1", "regen", "stage2", "select_cal"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.cmd == "stage1":
        cmd_stage1()
    elif args.cmd == "regen":
        cmd_regen(args.workers)
    elif args.cmd == "stage2":
        cmd_stage2()
    else:
        cmd_select_cal(args.workers)


if __name__ == "__main__":
    main()
