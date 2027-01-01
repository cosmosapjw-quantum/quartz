#!/usr/bin/env python3
"""Origin161 GPU student trainer: label and distillation arms with padded multi-width batching.

Every model of a group (configurations x widths x seeds) is one slice of stacked parameter tensors
with hidden size H = the group's largest width. Hidden units beyond a model's width are multiplied by
zero in the forward pass, start at zero and receive zero gradients, so AdamW keeps them at zero and
each slice trains as the separate model of its width (up to floating-point summation order).

Configurations (lam = teacher weight on labelled rows, T = distillation temperature)
  L      search targets only (512-iteration policy and value of the frozen network), labelled rows
  KF*    teacher f = the frozen hidden-32 network; labelled rows and, when present, the set U
  KS*    teacher = mean of the three early-stopped L-w32 students; labelled rows and U
Row loss with a search label:
  (1-lam)[CE(pi_s, p) + (v - v_hat)^2] + lam[T^2 CE(p_t^(T), p^(T)) + (v_t - v_hat)^2],
p_t^(T) proportional to p_t^(1/T), p^(T) = softmax(logits / T); a row of U carries only the teacher term.
Early stopping for every arm: every 10 epochs, search-target loss (CE + MSE) on calibration rows
128-255. Calibration roots 0-127 (width selection in C07) and test rows are measured after training
for the record only.
"""

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

D = Path(__file__).resolve().parent
RESEARCH = D.parents[3]
RUN = RESEARCH / "quartz_origin161_distill_deploy_run_20261207"
OUT = RUN / "learning161"
OUT160 = RESEARCH / "quartz_origin160_complete_cost_run_20261207" / "learning160"
OUT159 = RESEARCH / "quartz_origin159_compact_search_run_20261207" / "learning159"
FROZEN = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/frozen_models"
)
SEEDS = (1595101, 1595103, 1595107)
ROWS = 4096
ES_ROWS = (128, 256)
SEL_ROWS = (0, 128)
LABEL_WIDTHS = (2, 4, 8, 16, 32, 64, 128)
KD_WIDTHS = (2, 4, 8, 16, 32)
PILOT_LANES = ("chess", "gravity_connect4", "go9_cn", "gomoku9", "hex5", "tictactoe")
TRAIN = dict(
    optimizer="AdamW",
    lr=3e-3,
    weight_decay=1e-4,
    schedule="cosine_to_zero",
    epochs=200,
    batch=256,
    init="uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)), generator seed*1009+width (Origin160 rule)",
    order="per-model randperm, generator seed*7919+width*31+5 (Origin160 rule)",
)
EARLY_STOP = dict(
    rows="calibration rows 128-255",
    metric="search-target loss CE + MSE",
    every_epochs=10,
    keep="best weights; ties -> earlier epoch",
)
STAKE_EPS = 0.01
Q_VISITS = 4
CONFIGS = dict(
    L=dict(teacher=None, lam=0.0, T=1.0),
    LW=dict(teacher=None, lam=0.0, T=1.0, weight="stake"),
    KF=dict(teacher="frozen", lam=0.5, T=1.0),
    KFt2=dict(teacher="frozen", lam=0.5, T=2.0),
    KFl1=dict(teacher="frozen", lam=1.0, T=1.0),
    KS=dict(teacher="students32", lam=0.5, T=1.0),
    KSt2=dict(teacher="students32", lam=0.5, T=2.0),
    KSW=dict(teacher="students32", lam=0.5, T=1.0, weight="stake"),
)
NEG = -1e9
NAMES = ("w1", "b1", "wp", "bp", "wv", "bv")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_model(path):
    raw = Path(path).read_bytes()
    if raw[:8] != b"QZ139MLP":
        raise ValueError("not a QZ139MLP model: " + str(path))
    d, h, a = struct.unpack("<III", raw[8:20])
    v = np.frombuffer(raw[20:], dtype="<f4")
    shapes = dict(w1=(h, d), b1=(h,), wp=(a, h), bp=(a,), wv=(h,), bv=())
    out, o = {}, 0
    for key in NAMES:
        size = int(np.prod(shapes[key])) if shapes[key] else 1
        out[key] = v[o : o + size].reshape(shapes[key]).astype(np.float32)
        o += size
    if o != v.size or d != 256:
        raise ValueError("model size mismatch: " + str(path))
    return out, h, a


def actions_of(lane):
    return read_model(FROZEN / f"{lane}.bin")[2]


def pad_cols(a, width, fill):
    if a.shape[1] >= width:
        return a
    return np.concatenate(
        [a, np.full((a.shape[0], width - a.shape[1]), fill, dtype=a.dtype)], 1
    )


def sparse_rows(npz, lo=0, hi=None, labelled=True):
    """Legal-sparse arrays of a split: x, legal (-1 padded) and, for labelled rows, search P/V and frozen K/KV."""
    a = np.load(npz)
    sl = slice(lo, hi)
    legal = a["legal"][sl].astype(np.int64)
    ok = legal >= 0
    # Two legal moves may share one action index (chess960: a king move and a castling move). The native network
    # gives both the same logit and both enter its normaliser, so every probability below is over move slots.
    out = dict(x=a["x"][sl].astype(np.float32), legal=legal)
    if labelled:
        p = np.where(ok, a["policy"][sl], 0).astype(np.float64)
        k = np.where(ok, a["raw_policy"][sl], 0).astype(np.float64)
        if (p.sum(1) <= 0).any() or (k.sum(1) <= 0).any():
            raise ValueError("empty policy row in " + str(npz))
        p /= p.sum(1, keepdims=True)
        value = a["value"][sl].astype(np.float64)
        # search action values (root player's view); actions with fewer than Q_VISITS of the 512 visits take
        # the root value (inherited imputation rule, extended to rarely visited children whose q is noise)
        known = ok & np.isfinite(a["q"][sl]) & (a["visits"][sl] >= Q_VISITS)
        q = np.where(known, a["q"][sl], value[:, None])
        q = np.where(ok, q, -np.inf)
        stake = np.max(q, 1) - np.sum(p * np.where(ok, q, 0), 1)
        out.update(
            P=p.astype(np.float32),
            V=value.astype(np.float32),
            K=(k / k.sum(1, keepdims=True)).astype(np.float32),
            KV=a["raw_value"][sl].astype(np.float32),
            Q=np.where(ok, q, 0).astype(np.float32),
            stake=np.maximum(stake, 0).astype(np.float32),
        )
    return out


def shared_action_rows(legal):
    """Rows whose legal move list holds two moves with the same action index."""
    return int(sum(len(set(r[r >= 0].tolist())) != int((r >= 0).sum()) for r in legal))


def slot_log_multiplicity(legal):
    """ln of the number of legal moves that share each slot's action index (0 on unshared and padding slots).

    The native prior is a softmax over distinct actions whose mass is split evenly between the moves that share
    an action (verified on the stored chess960 priors), i.e. a softmax over move slots of l[a(m)] - ln n[a(m)]."""
    out = np.zeros(legal.shape, np.float32)
    distinct = np.where(legal >= 0, legal, -1 - np.arange(legal.shape[1])[None, :])
    s = np.sort(distinct, 1)
    for i in np.where((s[:, 1:] == s[:, :-1]).any(1))[0]:
        ok = legal[i] >= 0
        _, inverse, count = np.unique(
            legal[i][ok], return_inverse=True, return_counts=True
        )
        out[i, np.where(ok)[0]] = np.log(count[inverse])
    return out


def concat(parts):
    width = max(p["legal"].shape[1] for p in parts)
    out = {}
    for key in parts[0]:
        arrays = []
        for p in parts:
            v = p[key]
            if key == "legal":
                v = pad_cols(v, width, -1)
            elif v.ndim == 2 and key != "x":
                v = pad_cols(v, width, 0)
            arrays.append(v)
        out[key] = np.concatenate(arrays)
    return out


def labelled_rows(lane):
    rows = concat(
        [
            sparse_rows(OUT159 / "data" / lane / "train.npz"),
            sparse_rows(OUT160 / "data" / lane / "train2.npz"),
        ]
    )
    if rows["x"].shape[0] < ROWS:
        raise ValueError(f"{lane}: {rows['x'].shape[0]} labelled rows, {ROWS} required")
    return {k: v[:ROWS] for k, v in rows.items()}


def unlabelled_path(lane):
    return OUT / "unlabeled" / lane / "U161.npz"


class Split:
    """Device tensors of a split; legal_s pads with 0 (for gather), ok marks the legal move slots, logn is the
    log multiplicity of each slot's action among the legal moves."""

    def __init__(self, rows, actions, device):
        legal = torch.tensor(rows["legal"], device=device)
        self.ok = legal >= 0
        self.n = legal.shape[0]
        self.actions = actions
        self.x = torch.tensor(rows["x"], device=device)
        self.legal_s = torch.where(self.ok, legal, torch.zeros_like(legal))
        self.logn = torch.tensor(slot_log_multiplicity(rows["legal"]), device=device)
        for key in ("P", "V", "K", "KV", "labelled", "Q", "stake", "W"):
            if key in rows:
                setattr(self, key, torch.tensor(rows[key], device=device))
        if "P" in rows:
            self.best = self.legal_s.gather(1, self.P.argmax(1, keepdim=True)).squeeze(
                1
            )


def forward(params, hmask, x):
    z = (
        torch.relu(
            torch.einsum("mbd,mhd->mbh", x, params["w1"]) + params["b1"][:, None, :]
        )
        * hmask[:, None, :]
    )
    logits = torch.einsum("mbh,mah->mba", z, params["wp"]) + params["bp"][:, None, :]
    value = torch.tanh(
        torch.einsum("mbh,mh->mb", z, params["wv"]) + params["bv"][:, None]
    )
    return logits, value


def slot_logits(logits, legal, ok, logn):
    """Logits of the legal move slots, l[a(m)] - ln n[a(m)], padding slots at NEG; their softmax is the native
    prior over moves (equal to the distinct-action softmax wherever no two moves share an action)."""
    g = logits.gather(-1, legal.expand(logits.shape[:-1] + legal.shape[-1:])) - logn
    return g.masked_fill(~ok, NEG)


def pad_hidden(key, value, h, H):
    if key in ("w1",):
        return torch.cat(
            [value, torch.zeros((H - h,) + tuple(value.shape[1:]), dtype=value.dtype)],
            0,
        )
    if key in ("b1", "wv"):
        return torch.cat([value, torch.zeros(H - h, dtype=value.dtype)])
    if key == "wp":
        return torch.cat(
            [value, torch.zeros(value.shape[0], H - h, dtype=value.dtype)], 1
        )
    return value


def init_params(specs, actions, device):
    """Origin160 initialisation per model (same generator and draw order), zero-padded to H."""
    H = max(s["width"] for s in specs)
    shapes = dict(
        w1=lambda h: (h, 256),
        b1=lambda h: (h,),
        wp=lambda h: (actions, h),
        bp=lambda h: (actions,),
        wv=lambda h: (h,),
        bv=lambda h: (),
    )
    fan = dict(
        w1=lambda h: 256,
        b1=lambda h: 256,
        wp=lambda h: h,
        bp=lambda h: h,
        wv=lambda h: h,
        bv=lambda h: h,
    )
    stacked = {k: [] for k in NAMES}
    hmask = torch.zeros(len(specs), H)
    for i, spec in enumerate(specs):
        h = spec["width"]
        g = torch.Generator().manual_seed(int(spec["seed"]) * 1009 + h)
        for key in NAMES:
            bound = 1.0 / math.sqrt(fan[key](h))
            value = (
                torch.rand(shapes[key](h), generator=g, dtype=torch.float64) * 2 - 1
            ) * bound
            stacked[key].append(pad_hidden(key, value, h, H))
        hmask[i, :h] = 1
    return {
        k: torch.stack(v).to(device=device, dtype=torch.float32)
        for k, v in stacked.items()
    }, hmask.to(device)


def stack_files(paths, device):
    models = [read_model(p) for p in paths]
    H = max(h for _, h, _ in models)
    stacked = {k: [] for k in NAMES}
    hmask = torch.zeros(len(models), H)
    for i, (p, h, _) in enumerate(models):
        for key in NAMES:
            stacked[key].append(
                pad_hidden(key, torch.tensor(p[key], dtype=torch.float64), h, H)
            )
        hmask[i, :h] = 1
    return {
        k: torch.stack(v).to(device=device, dtype=torch.float32)
        for k, v in stacked.items()
    }, hmask.to(device)


@torch.no_grad()
def outputs(params, hmask, split, chunk=1024):
    """Legal-sparse probabilities (m, n, L) and values (m, n) of stacked models on a split."""
    m = hmask.shape[0]
    probs, values = [], []
    for s in range(0, split.n, chunk):
        idx = torch.arange(s, min(split.n, s + chunk), device=split.x.device)
        logits, value = forward(params, hmask, split.x[idx].expand(m, -1, -1))
        ok = split.ok[idx]
        p = (
            torch.softmax(
                slot_logits(logits, split.legal_s[idx], ok, split.logn[idx]), -1
            )
            * ok.float()
        )
        probs.append(p)
        values.append(value)
    return torch.cat(probs, 1), torch.cat(values, 1)


def temper(p, ok, T):
    if T == 1.0:
        return p
    q = p.clamp_min(0) ** (1.0 / T) * ok.float()
    return q / q.sum(-1, keepdim=True)


def batch_loss(params, hmask, pool, idx, teacher, lam, invT, T2, tid, wflag):
    logits, value = forward(params, hmask, pool.x[idx])
    s = slot_logits(logits, pool.legal_s[idx], pool.ok[idx], pool.logn[idx])
    lp = torch.log_softmax(s, -1)
    weight = 1 + wflag[:, None] * (
        pool.W[idx] - 1
    )  # stake weight on the policy term (LW arm)
    search = -weight * (pool.P[idx] * lp).sum(-1) + (value - pool.V[idx]) ** 2
    if teacher is None:
        return search.mean(1)
    lab = pool.labelled[idx]
    lpT = torch.log_softmax(s * invT[:, None, None], -1)
    sel = tid[:, None].expand_as(idx)
    kd = (
        T2[:, None] * -(teacher["P"][sel, idx] * lpT).sum(-1)
        + (value - teacher["V"][sel, idx]) ** 2
    )
    row = lab * ((1 - lam[:, None]) * search + lam[:, None] * kd) + (1 - lab) * kd
    return row.mean(1)


MEASURES = ("loss", "ce", "mse", "top1_agreement", "kl_frozen", "raw_regret")


@torch.no_grad()
def measure(params, hmask, split, chunk=512):
    """Search-target loss terms, agreement, KL to the frozen prior, and the raw-policy regret proxy:
    q*(x) - q(argmax student prior) under the row's own 512-iteration search values (no search)."""
    m = hmask.shape[0]
    acc = torch.zeros(len(MEASURES), m, dtype=torch.float64, device=split.x.device)
    for s in range(0, split.n, chunk):
        idx = torch.arange(s, min(split.n, s + chunk), device=split.x.device)
        logits, value = forward(params, hmask, split.x[idx].expand(m, -1, -1))
        legal = split.legal_s[idx].expand(m, -1, -1)
        g = slot_logits(logits, legal, split.ok[idx], split.logn[idx])
        lp = torch.log_softmax(g, -1)
        ce = -(split.P[idx] * lp).sum(-1)
        mse = (value - split.V[idx]) ** 2
        slot = g.argmax(-1, keepdim=True)  # first slot of the largest prior
        top = (legal.gather(-1, slot).squeeze(-1) == split.best[idx]).double()
        K = split.K[idx]
        kl = (K * (torch.log(K.clamp_min(1e-30)) - lp)).sum(-1)
        Q = split.Q[idx].expand(m, -1, -1)
        q_choice = Q.gather(-1, slot).squeeze(-1)
        q_star = Q.masked_fill(~split.ok[idx], -1e9).max(-1).values
        regret = q_star - q_choice
        acc += torch.stack(
            [
                (ce + mse).sum(1),
                ce.sum(1),
                mse.sum(1),
                top.sum(1),
                kl.sum(1),
                regret.sum(1),
            ]
        ).double()
    acc /= split.n
    return {k: acc[i].tolist() for i, k in enumerate(MEASURES)}


def train_group(specs, pool, teacher, es, device):
    """One batched training path per spec on a shared pool; early-stopping snapshots on es rows."""
    m = len(specs)
    params, hmask = init_params(specs, pool.actions, device)
    for value in params.values():
        value.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        list(params.values()), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"]
    )
    lam = torch.tensor([s["lam"] for s in specs], device=device)
    invT = torch.tensor([1.0 / s["T"] for s in specs], device=device)
    T2 = torch.tensor([s["T"] ** 2 for s in specs], device=device)
    tid = torch.tensor([s.get("tid", 0) for s in specs], device=device)
    wflag = torch.tensor(
        [1.0 if s.get("weight") == "stake" else 0.0 for s in specs], device=device
    )
    n, batch = pool.n, TRAIN["batch"]
    steps_per_epoch = math.ceil(n / batch)
    total = TRAIN["epochs"] * steps_per_epoch
    generators = [
        torch.Generator().manual_seed(int(s["seed"]) * 7919 + s["width"] * 31 + 5)
        for s in specs
    ]
    best, step = None, 0
    for epoch in range(1, TRAIN["epochs"] + 1):
        perms = torch.stack([torch.randperm(n, generator=g) for g in generators]).to(
            device
        )
        for k in range(steps_per_epoch):
            idx = perms[:, k * batch : (k + 1) * batch]
            loss = batch_loss(
                params, hmask, pool, idx, teacher, lam, invT, T2, tid, wflag
            )
            for group in optimizer.param_groups:
                group["lr"] = TRAIN["lr"] * 0.5 * (1 + math.cos(math.pi * step / total))
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            optimizer.step()
            step += 1
        if epoch % EARLY_STOP["every_epochs"] == 0:
            current = {k: v.detach() for k, v in params.items()}
            cal = torch.tensor(
                measure(current, hmask, es)["loss"], device=device, dtype=torch.float64
            )
            if best is None:
                best = dict(
                    loss=cal.clone(),
                    epoch=torch.full((m,), epoch, device=device),
                    params={k: v.clone() for k, v in current.items()},
                )
            else:
                better = cal < best["loss"]
                best["loss"] = torch.where(better, cal, best["loss"])
                best["epoch"] = torch.where(
                    better, torch.full_like(best["epoch"], epoch), best["epoch"]
                )
                for key, value in current.items():
                    shape = (m,) + (1,) * (value.dim() - 1)
                    best["params"][key] = torch.where(
                        better.view(shape), value, best["params"][key]
                    )
    final = {k: v.detach() for k, v in params.items()}
    return final, best, hmask, total


def model_bytes(params, i, width, actions):
    take = dict(
        w1=params["w1"][i, :width],
        b1=params["b1"][i, :width],
        wp=params["wp"][i, :, :width],
        bp=params["bp"][i],
        wv=params["wv"][i, :width],
        bv=params["bv"][i].reshape(1),
    )
    parts = [
        np.ascontiguousarray(take[k].detach().cpu().numpy().astype("<f4")).tobytes()
        for k in NAMES
    ]
    return b"QZ139MLP" + struct.pack("<III", 256, width, actions) + b"".join(parts)


def select(params, hmask, indices):
    index = torch.tensor(indices, device=hmask.device)
    return {k: v[index] for k, v in params.items()}, hmask[index]


def run_lane(lane, tag, configs, label_widths, kd_widths, use_u, device):
    final_dir = OUT / tag / lane
    if (final_dir / "TRAIN161.json").exists():
        return dict(lane=lane, reused=True)
    work = OUT / tag / ("pending_" + lane)
    work.mkdir(parents=True, exist_ok=False)
    t_lane = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    actions = actions_of(lane)
    lab = labelled_rows(lane)
    stake = lab["stake"].astype(np.float64) + STAKE_EPS
    lab["W"] = (stake / stake.mean()).astype(np.float32)
    stake_info = dict(
        mean=float(lab["stake"].mean()),
        median=float(np.median(lab["stake"])),
        zero_share=float((lab["stake"] < 1e-6).mean()),
        eps=STAKE_EPS,
        q_visits=Q_VISITS,
        weight_max=float(lab["W"].max()),
        weight_min=float(lab["W"].min()),
    )
    parts = [dict(lab, labelled=np.ones(ROWS, np.float32))]
    u_rows = 0
    if use_u:
        u = np.load(unlabelled_path(lane))
        u_rows = int(u["x"].shape[0])
        width = u["legal"].shape[1]
        zero2, zero1 = (
            np.zeros((u_rows, width), np.float32),
            np.zeros(u_rows, np.float32),
        )
        parts.append(
            dict(
                x=u["x"].astype(np.float32),
                legal=u["legal"].astype(np.int64),
                P=zero2,
                V=zero1,
                K=zero2,
                KV=zero1,
                Q=zero2,
                stake=zero1,
                W=np.ones(u_rows, np.float32),
                labelled=zero1,
            )
        )
    pool_rows = concat(parts)
    pool_l = Split({k: v[:ROWS] for k, v in pool_rows.items()}, actions, device)
    pool_k = Split(pool_rows, actions, device)
    cal = OUT159 / "data" / lane / "calibration.npz"
    held = dict(
        es=sparse_rows(cal, *ES_ROWS),
        sel=sparse_rows(cal, *SEL_ROWS),
        test=sparse_rows(OUT159 / "data" / lane / "test.npz"),
    )
    shared = dict(
        labelled=shared_action_rows(pool_rows["legal"][:ROWS]),
        unlabelled=shared_action_rows(pool_rows["legal"][ROWS:]),
        **{k: shared_action_rows(v["legal"]) for k, v in held.items()},
    )
    es = Split(held["es"], actions, device)
    splits = dict(
        train=pool_l,
        es=es,
        sel=Split(held["sel"], actions, device),
        test=Split(held["test"], actions, device),
    )
    fparams, fmask = stack_files([FROZEN / f"{lane}.bin"], device)
    fp, fv = outputs(fparams, fmask, pool_k)
    identity = dict(
        max_abs_policy=float((fp[0, :ROWS] - pool_l.K).abs().max()),
        max_abs_value=float((fv[0, :ROWS] - pool_l.KV).abs().max()),
    )
    if identity["max_abs_policy"] > 1e-4 or identity["max_abs_value"] > 1e-4:
        raise ValueError(
            f"{lane}: torch forward of the frozen network differs from the stored native outputs {identity}"
        )
    records, groups, updates = {}, {}, 0
    # group 1: label arms (search targets on labelled rows; LW weights the policy term by the decision stake)
    specs = [
        dict(name=f"L_w{h}_s{s}", arm="L", width=h, seed=s, lam=0.0, T=1.0)
        for h in label_widths
        for s in SEEDS
    ]
    if "LW" in configs:
        specs += [
            dict(
                name=f"LW_w{h}_s{s}",
                arm="LW",
                width=h,
                seed=s,
                lam=0.0,
                T=1.0,
                weight="stake",
            )
            for h in kd_widths
            for s in SEEDS
        ]
    t0 = time.perf_counter()
    final, best, hmask, steps = train_group(specs, pool_l, None, es, device)
    groups["L"] = dict(
        models=len(specs), steps=steps, gpu_wall_s=time.perf_counter() - t0
    )
    updates += steps * len(specs)
    kept = [(specs, best, hmask, final)]
    teacher_info = {}
    kd = [c for c in configs if CONFIGS[c]["teacher"] is not None]
    if kd:
        need = sorted({(CONFIGS[c]["teacher"], CONFIGS[c]["T"]) for c in kd})
        base = {}
        if any(t == "frozen" for t, _ in need):
            base["frozen"] = (fp[0], fv[0])
        if any(t == "students32" for t, _ in need):
            idx32 = [
                i for i, s in enumerate(specs) if s["width"] == 32 and s["arm"] == "L"
            ]
            sp, sm = select(best["params"], hmask, idx32)
            p32, v32 = outputs(sp, sm, pool_k)
            base["students32"] = (p32.mean(0), v32.mean(0))
            teacher_info["students32"] = [specs[i]["name"] for i in idx32]
        stackP = [temper(base[t][0], pool_k.ok, T) for t, T in need]
        stackV = [base[t][1] for t, _ in need]
        teacher = dict(P=torch.stack(stackP), V=torch.stack(stackV))
        tid_of = {key: i for i, key in enumerate(need)}
        specs_k = []
        for c in kd:
            cfg = CONFIGS[c]
            for h in kd_widths:
                for s in SEEDS:
                    specs_k.append(
                        dict(
                            name=f"{c}_w{h}_s{s}",
                            arm=c,
                            width=h,
                            seed=s,
                            lam=cfg["lam"],
                            T=cfg["T"],
                            tid=tid_of[(cfg["teacher"], cfg["T"])],
                            teacher=cfg["teacher"],
                            weight=cfg.get("weight"),
                        )
                    )
        t0 = time.perf_counter()
        final_k, best_k, hmask_k, steps_k = train_group(
            specs_k, pool_k, teacher, es, device
        )
        groups["KD"] = dict(
            models=len(specs_k), steps=steps_k, gpu_wall_s=time.perf_counter() - t0
        )
        updates += steps_k * len(specs_k)
        kept.append((specs_k, best_k, hmask_k, final_k))
    for specs_g, best_g, hmask_g, final_g in kept:
        metrics = {
            name: measure(best_g["params"], hmask_g, split)
            for name, split in splits.items()
        }
        # fixed-200 weights on the labelled rows: a converged training loss, the lower side of the
        # capacity bracket used by R05 (held-out loss of the stopped model minus this loss)
        metrics["train_final200"] = measure(final_g, hmask_g, pool_l)
        metrics["sel_final200"] = measure(final_g, hmask_g, splits["sel"])
        for i, spec in enumerate(specs_g):
            raw = model_bytes(best_g["params"], i, spec["width"], actions)
            (work / (spec["name"] + ".bin")).write_bytes(raw)
            records[spec["name"]] = dict(
                arm=spec["arm"],
                width=spec["width"],
                seed=spec["seed"],
                lam=spec["lam"],
                T=spec["T"],
                teacher=spec.get("teacher"),
                weight=spec.get("weight"),
                bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                parameters=(len(raw) - 20) // 4,
                best_epoch=int(best_g["epoch"][i]),
                metrics={
                    split: {k: v[i] for k, v in m.items()}
                    for split, m in metrics.items()
                },
            )
    summary = dict(
        schema="origin161_student_training/v1",
        lane=lane,
        tag=tag,
        actions=actions,
        rows=ROWS,
        unlabelled_rows=u_rows,
        configs={c: CONFIGS[c] for c in configs},
        label_widths=list(label_widths),
        kd_widths=list(kd_widths),
        seeds=list(SEEDS),
        train=TRAIN,
        early_stop=EARLY_STOP,
        frozen_identity=identity,
        teachers=teacher_info,
        stake=stake_info,
        models=records,
        groups=groups,
        prior="softmax over legal move slots (native semantics; moves sharing an action share its logit)",
        shared_action_rows=shared,
        optimizer_updates=updates,
        inputs=dict(
            train159=sha(OUT159 / "data" / lane / "train.npz"),
            train2=sha(OUT160 / "data" / lane / "train2.npz"),
            calibration=sha(cal),
            test=sha(OUT159 / "data" / lane / "test.npz"),
            frozen=sha(FROZEN / f"{lane}.bin"),
            unlabelled=sha(unlabelled_path(lane)) if use_u else None,
        ),
        producer_sha256=sha(__file__),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(0),
        cost=dict(
            gpu_wall_s=time.perf_counter() - t_lane,
            gpu_peak_memory_bytes=int(torch.cuda.max_memory_allocated()),
            unit="GPU wall seconds on one device; typed separately from native CPU",
        ),
    )
    (work / "TRAIN161.json").write_text(
        json.dumps(summary, sort_keys=True, indent=1) + "\n"
    )
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    work.rename(final_dir)
    print(
        "TRAIN161",
        tag,
        lane,
        len(records),
        {k: round(v["gpu_wall_s"], 1) for k, v in groups.items()},
        flush=True,
    )
    return dict(
        lane=lane, models=len(records), gpu_wall_s=summary["cost"]["gpu_wall_s"]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pilot", "train"))
    parser.add_argument("--lane", action="append")
    parser.add_argument("--tag")
    parser.add_argument("--configs", default="L,KF,KS")
    parser.add_argument("--unlabelled", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "GPU expected"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "pilot":
        tag = args.tag or "pilot_r05"
        lanes = args.lane or list(PILOT_LANES)
        configs = args.configs.split(",")
        label_widths, kd_widths = KD_WIDTHS, KD_WIDTHS
    else:
        tag = args.tag or "c04"
        lanes = args.lane or sorted(
            p.name for p in (OUT159 / "data").iterdir() if (p / "GEN159.json").exists()
        )
        configs = args.configs.split(",")
        label_widths, kd_widths = LABEL_WIDTHS, KD_WIDTHS
    if "L" not in configs:
        raise ValueError("the label arm is required (teacher of KS and comparator)")
    t0, c0 = time.perf_counter(), time.process_time()
    results = [
        run_lane(lane, tag, configs, label_widths, kd_widths, args.unlabelled, device)
        for lane in lanes
    ]
    (RUN / "cost161").mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (RUN / "cost161" / f"train-{tag}-{stamp}.json").write_text(
        json.dumps(
            dict(
                schema="origin161_command_cost/v1",
                command=f"train161 {args.command}",
                tag=tag,
                lanes=lanes,
                configs=configs,
                unlabelled=args.unlabelled,
                wall_s=time.perf_counter() - t0,
                process_cpu_s=time.process_time() - c0,
                results=results,
                unit="GPU wall seconds; host process CPU recorded separately",
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
