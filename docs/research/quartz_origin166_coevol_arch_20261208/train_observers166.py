#!/usr/bin/env python3
"""Origin166 C04 (Experiment B): Dynamic CPU Search Observers, Exact Rust AVX2/FMA Parity,
Partial Predictive Information Beyond LSTM, and 7-Fold Leave-One-Game-Family-Out (LOFGO).

Zero game-specific hyperparameters; trains all 6 learned observer architectures using
Kendall-Gal homoscedastic proper-scoring multi-task loss:
  1. Heteroscedastic correlated Gaussian NLL on relative gap delta D = delta_a1 - delta_a0
  2. 3-quantile pinball loss (tau in {0.10, 0.50, 0.90})
  3. Binary cross-entropy + Brier proper score on argmax flip
  4. Huber loss on log computation cost (us)
  5. Huber loss on counterfactual realized terminal decision gain G(q | H_t)

Exports exact QZ166OBS binary weights matching src/mcts/observer166.rs byte-for-byte.
"""

import gzip
import json
import math
import os
import resource
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
BIN = RUN / "native166" / "mcts_demo166"
CF_DIR = RUN / "exp_a_counterfactual166"
OUT = RUN / "exp_b_observers166"
OUT.mkdir(parents=True, exist_ok=True)

OBS_X_DIM = 16
OBS_IN_DIM = 19  # 16 telemetry + 3 one-hot q_id
OBS_OUT_DIM = 10
OBS_H_DIM = 32
OBS_PHI_DIM = 8
CTM_M = 4
CTM_J = 32
CMM_SLOTS = 4
CMM_D = 16

KIND_ID = {
    "stat": 0,
    "mlp": 1,
    "lstm": 2,
    "lstm_res": 3,
    "ctm": 4,
    "plastic_ctm": 5,
    "cmm_koopman": 6,
}


def ctm_decays_tensor(device):
    vals = [
        math.exp(math.log(0.50) + (j / (CTM_J - 1)) * (math.log(0.95) - math.log(0.50)))
        for j in range(CTM_J)
    ]
    return torch.tensor(vals, dtype=torch.float32, device=device)


def extract_phi_t(x):
    # x: (..., 16)
    p = x[..., :OBS_PHI_DIM].clamp(-16.0, 16.0)
    nrm = p.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return p / nrm


def decode_raw(raw, sync_override=None):
    # Exact match to ObserverPrediction166::from_raw in observer166.rs
    mean_d = raw[..., 0].clamp(-2.0, 2.0)
    std_d = raw[..., 1].clamp(-8.0, 4.0).exp().clamp(1e-4, 2.0)
    cov12 = torch.tanh(raw[..., 2]) * std_d * std_d * 0.95
    q50 = raw[..., 4]
    q10 = q50 - F.softplus(raw[..., 3].clamp(-15.0, 15.0))
    q90 = q50 + F.softplus(raw[..., 5].clamp(-15.0, 15.0))
    p_flip = torch.sigmoid(raw[..., 6].clamp(-20.0, 20.0))
    pred_gain = torch.tanh(raw[..., 7])
    log_cost = raw[..., 8].clamp(0.0, 14.0)
    sync = sync_override if sync_override is not None else torch.tanh(raw[..., 9]).abs()
    return dict(
        mean_rel_gap_delta=mean_d,
        std_rel_gap_delta=std_d,
        cov_top12=cov12,
        q10=q10,
        q50=q50,
        q90=q90,
        p_flip=p_flip,
        pred_gain=pred_gain,
        pred_log_cost_us=log_cost,
        sync_regime_score=sync,
    )


class MlpObsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(OBS_H_DIM, OBS_IN_DIM) * 0.12)
        self.b1 = nn.Parameter(torch.zeros(OBS_H_DIM))
        self.w2 = nn.Parameter(torch.randn(OBS_OUT_DIM, OBS_H_DIM) * 0.12)
        self.b2 = nn.Parameter(torch.zeros(OBS_OUT_DIM))

    def forward_seq(self, x_seq, q_seq, fb_seq=None):
        # x_seq: (B, T, 16), q_seq: (B, T) long
        xq = torch.cat([x_seq.clamp(-16.0, 16.0), F.one_hot(q_seq, 3).float()], dim=-1)
        h = torch.tanh(F.linear(xq, self.w1, self.b1))
        raw = F.linear(h, self.w2, self.b2)
        return decode_raw(raw)

    def flat_params(self):
        return torch.cat(
            [
                self.w1.reshape(-1),
                self.b1.reshape(-1),
                self.w2.reshape(-1),
                self.b2.reshape(-1),
            ]
        )


class LstmObsNet(nn.Module):
    def __init__(self, use_residual=False, lambda_ridge=1.5):
        super().__init__()
        self.use_residual = use_residual
        self.lambda_ridge = lambda_ridge
        g4 = 4 * OBS_H_DIM
        self.w_ih = nn.Parameter(torch.randn(g4, OBS_IN_DIM) * 0.10)
        self.w_hh = nn.Parameter(torch.randn(g4, OBS_H_DIM) * 0.10)
        self.bias = nn.Parameter(torch.zeros(g4))
        self.w_out = nn.Parameter(torch.randn(OBS_OUT_DIM, OBS_H_DIM) * 0.10)
        self.b_out = nn.Parameter(torch.zeros(OBS_OUT_DIM))

    def forward_seq(self, x_seq, q_seq, fb_seq=None):
        B, T, _ = x_seq.shape
        dev = x_seq.device
        xq = torch.cat([x_seq.clamp(-16.0, 16.0), F.one_hot(q_seq, 3).float()], dim=-1)
        h = torch.zeros(B, OBS_H_DIM, device=dev)
        c = torch.zeros(B, OBS_H_DIM, device=dev)
        # Root-local Sherman-Morrison ridge state (exact parity with observer166.rs!)
        P = (
            torch.eye(OBS_PHI_DIM, device=dev).unsqueeze(0).expand(B, -1, -1).clone()
            / self.lambda_ridge
        )
        b_r = torch.zeros(B, OBS_PHI_DIM, device=dev)
        outs = []
        for t in range(T):
            gates = F.linear(xq[:, t], self.w_ih) + F.linear(h, self.w_hh) + self.bias
            gi, gf, gg, go = gates.chunk(4, dim=-1)
            gi = torch.sigmoid(gi.clamp(-20.0, 20.0))
            gf = torch.sigmoid(gf.clamp(-20.0, 20.0))
            gg = torch.tanh(gg)
            go = torch.sigmoid(go.clamp(-20.0, 20.0))
            c = gf * c + gi * gg
            h = go * torch.tanh(c)
            raw = F.linear(h, self.w_out, self.b_out)
            phi = extract_phi_t(x_seq[:, t])
            if self.use_residual:
                pb = torch.bmm(P, b_r.unsqueeze(-1)).squeeze(-1)
                r_hat = (phi * pb).sum(dim=-1).clamp(-0.5, 0.5)
                raw = raw.clone()
                raw[:, 7] = raw[:, 7] + r_hat
            pred_gain_t = torch.tanh(raw[:, 7])
            outs.append(raw)
            if self.use_residual and fb_seq is not None:
                err = (fb_seq[:, t] - pred_gain_t.detach()).clamp(-2.0, 2.0)
                p_phi = torch.bmm(P, phi.unsqueeze(-1)).squeeze(-1)
                denom = (1.0 + (phi * p_phi).sum(dim=-1)).clamp_min(1e-6)
                P = P - torch.bmm(p_phi.unsqueeze(2), p_phi.unsqueeze(1)) / denom.view(
                    B, 1, 1
                )
                P = 0.5 * (P + P.transpose(1, 2))
                diag_idx = torch.arange(OBS_PHI_DIM, device=dev)
                P[:, diag_idx, diag_idx] = P[:, diag_idx, diag_idx].clamp_min(1e-6)
                b_r = b_r + phi * err.unsqueeze(-1)
        return decode_raw(torch.stack(outs, dim=1))

    def flat_params(self):
        return torch.cat(
            [
                self.w_ih.reshape(-1),
                self.w_hh.reshape(-1),
                self.bias.reshape(-1),
                self.w_out.reshape(-1),
                self.b_out.reshape(-1),
            ]
        )


class CtmObsNet(nn.Module):
    def __init__(self, plastic=False, alpha_fast=0.85, eta_fast=0.10, beta_max=0.50):
        super().__init__()
        self.plastic = plastic
        self.alpha_fast = alpha_fast
        self.eta_fast = eta_fast
        self.beta_max = beta_max
        self.w_in = nn.Parameter(torch.randn(OBS_H_DIM, OBS_IN_DIM + CTM_J) * 0.10)
        self.b_in = nn.Parameter(torch.zeros(OBS_H_DIM))
        self.u_nlm = nn.Parameter(torch.randn(OBS_H_DIM, CTM_M) * 0.25)
        self.c_nlm = nn.Parameter(torch.zeros(OBS_H_DIM))
        self.w_out = nn.Parameter(torch.randn(OBS_OUT_DIM, CTM_J) * 0.12)
        self.b_out = nn.Parameter(torch.zeros(OBS_OUT_DIM))

    def forward_seq(self, x_seq, q_seq, fb_seq=None):
        B, T, _ = x_seq.shape
        dev = x_seq.device
        xq = torch.cat([x_seq.clamp(-16.0, 16.0), F.one_hot(q_seq, 3).float()], dim=-1)
        gammas = ctm_decays_tensor(dev)
        u_idx = torch.tensor(
            [j % OBS_H_DIM for j in range(CTM_J)], dtype=torch.long, device=dev
        )
        v_idx = torch.tensor(
            [(j * 7 + 3) % OBS_H_DIM for j in range(CTM_J)],
            dtype=torch.long,
            device=dev,
        )
        hist = torch.zeros(B, OBS_H_DIM, CTM_M, device=dev)
        sync = torch.zeros(B, CTM_J, device=dev)
        w_fast = torch.zeros(B, OBS_H_DIM, OBS_PHI_DIM, device=dev)
        outs, sync_norms = [], []
        for t in range(T):
            inp = torch.cat([xq[:, t], sync], dim=-1)
            a_t = F.linear(inp, self.w_in, self.b_in)
            phi = extract_phi_t(x_seq[:, t])
            if self.plastic:
                a_t = a_t + torch.bmm(w_fast, phi.unsqueeze(-1)).squeeze(-1)
            hist = torch.cat([a_t.unsqueeze(-1), hist[:, :, :-1]], dim=-1)
            z = torch.tanh(
                (hist * self.u_nlm.unsqueeze(0)).sum(dim=-1) + self.c_nlm.unsqueeze(0)
            )
            sync = (1.0 - gammas) * (z[:, u_idx] * z[:, v_idx]) + gammas * sync
            sn = (sync * sync).mean(dim=-1).sqrt().clamp_max(1.0)
            raw = F.linear(sync, self.w_out, self.b_out)
            outs.append(raw)
            sync_norms.append(sn)
            if self.plastic and fb_seq is not None:
                pred_gain_t = torch.tanh(raw[:, 7]).detach()
                e_clip = (fb_seq[:, t] - pred_gain_t).clamp(-1.0, 1.0)
                w_fast = self.alpha_fast * w_fast + self.eta_fast * e_clip.view(
                    B, 1, 1
                ) * torch.bmm(z.detach().unsqueeze(2), phi.unsqueeze(1))
                frob = w_fast.flatten(1).norm(dim=1).clamp_min(1e-8)
                scale = (self.beta_max / frob).clamp_max(1.0).view(B, 1, 1)
                w_fast = w_fast * scale
        return decode_raw(
            torch.stack(outs, dim=1), sync_override=torch.stack(sync_norms, dim=1)
        )

    def flat_params(self):
        return torch.cat(
            [
                self.w_in.reshape(-1),
                self.b_in.reshape(-1),
                self.u_nlm.reshape(-1),
                self.c_nlm.reshape(-1),
                self.w_out.reshape(-1),
                self.b_out.reshape(-1),
            ]
        )


class CmmKoopmanObsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_enc = nn.Parameter(torch.randn(CMM_D, OBS_IN_DIM) * 0.12)
        self.b_enc = nn.Parameter(torch.zeros(CMM_D))
        self.w_q = nn.Parameter(torch.randn(CMM_D, CMM_D) * 0.12)
        self.w_k = nn.Parameter(torch.randn(CMM_D, CMM_D) * 0.12)
        self.w_v = nn.Parameter(torch.randn(CMM_D, CMM_D) * 0.12)
        self.w_out = nn.Parameter(torch.randn(OBS_OUT_DIM, 2 * CMM_D) * 0.12)
        self.b_out = nn.Parameter(torch.zeros(OBS_OUT_DIM))

    def forward_seq(self, x_seq, q_seq, fb_seq=None):
        B, T, _ = x_seq.shape
        dev = x_seq.device
        xq = torch.cat([x_seq.clamp(-16.0, 16.0), F.one_hot(q_seq, 3).float()], dim=-1)
        stm = torch.zeros(B, CMM_SLOTS, CMM_D, device=dev)
        ltm = torch.zeros(B, CMM_SLOTS, CMM_D, device=dev)
        outs, innovs = [], []
        for t in range(T):
            prev_stm = stm
            ltm_mean = ltm.mean(dim=1)
            enc = torch.tanh(
                F.linear(xq[:, t], self.w_enc, self.b_enc) + 0.3 * ltm_mean
            )
            stm = torch.cat([enc.unsqueeze(1), stm[:, :-1, :]], dim=1)
            q_l = F.linear(ltm, self.w_q)
            k_s = F.linear(stm, self.w_k)
            v_s = F.linear(stm, self.w_v)
            att = torch.softmax(torch.bmm(q_l, k_s.transpose(1, 2)) / 4.0, dim=-1)
            upd = torch.bmm(att, v_s)
            ltm = torch.tanh(0.85 * ltm + 0.15 * upd)
            kn = ((stm - prev_stm).flatten(1).norm(dim=1) / 4.0).clamp_max(1.0)
            feat = torch.cat([stm.mean(dim=1), ltm.mean(dim=1)], dim=-1)
            raw = F.linear(feat, self.w_out, self.b_out)
            outs.append(raw)
            innovs.append(kn)
        return decode_raw(
            torch.stack(outs, dim=1), sync_override=torch.stack(innovs, dim=1)
        )

    def flat_params(self):
        return torch.cat(
            [
                self.w_enc.reshape(-1),
                self.b_enc.reshape(-1),
                self.w_q.reshape(-1),
                self.w_k.reshape(-1),
                self.w_v.reshape(-1),
                self.w_out.reshape(-1),
                self.b_out.reshape(-1),
            ]
        )


def make_model(kind):
    if kind == "mlp":
        return MlpObsNet()
    if kind == "lstm":
        return LstmObsNet(use_residual=False)
    if kind == "lstm_res":
        return LstmObsNet(use_residual=True, lambda_ridge=1.5)
    if kind == "ctm":
        return CtmObsNet(plastic=False)
    if kind == "plastic_ctm":
        return CtmObsNet(plastic=True, alpha_fast=0.85, eta_fast=0.10, beta_max=0.50)
    if kind == "cmm_koopman":
        return CmmKoopmanObsNet()
    raise ValueError(kind)


def export_qz166obs(path, kind, model):
    vec = model.flat_params().detach().cpu().float().numpy()
    hdr = b"QZ166OBS" + struct.pack(
        "<IIffffI", KIND_ID[kind], len(vec), 1.5, 0.85, 0.10, 0.50, 0
    )
    Path(path).write_bytes(hdr + np.ascontiguousarray(vec, dtype="<f4").tobytes())


def load_cf_sequences():
    seqs = []
    for p in sorted(CF_DIR.glob("*_cf.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for ln in f:
                r = json.loads(ln)
                st = r["steps"]
                if len(st) != 4:
                    continue
                seqs.append(
                    dict(
                        lane=r["lane"],
                        family=r["family"],
                        split=r["split"],
                        x=np.array([s["x"] for s in st], dtype=np.float32),
                        q=np.array([s["q_id"] for s in st], dtype=np.int64),
                        d_rel=np.array([s["d_rel"] for s in st], dtype=np.float32),
                        cov_emp=np.array(
                            [s["delta_a0"] * s["delta_a1"] for s in st],
                            dtype=np.float32,
                        ),
                        flipped=np.array(
                            [1.0 if s["flipped"] else 0.0 for s in st], dtype=np.float32
                        ),
                        gain=np.array(
                            [s["realized_gain"] for s in st], dtype=np.float32
                        ),
                        log_cost=np.array(
                            [math.log(max(s["cost_us"], 1.0)) for s in st],
                            dtype=np.float32,
                        ),
                    )
                )
    return seqs


def pack_tensors(rows, dev):
    return dict(
        x=torch.tensor(np.stack([r["x"] for r in rows]), device=dev),
        q=torch.tensor(np.stack([r["q"] for r in rows]), device=dev),
        d_rel=torch.tensor(np.stack([r["d_rel"] for r in rows]), device=dev),
        cov_emp=torch.tensor(np.stack([r["cov_emp"] for r in rows]), device=dev),
        flipped=torch.tensor(np.stack([r["flipped"] for r in rows]), device=dev),
        gain=torch.tensor(np.stack([r["gain"] for r in rows]), device=dev),
        log_cost=torch.tensor(np.stack([r["log_cost"] for r in rows]), device=dev),
    )


def pinball(pred, target, tau):
    e = target - pred
    return torch.maximum(tau * e, (tau - 1.0) * e).mean()


def eval_stat_baseline(batch):
    # Analytical StatObserver predictions (0 learned params)
    x = batch["x"]
    q = batch["q"]
    gap = x[..., 3].clamp_min(0.0)
    s1 = x[..., 5].clamp(0.01, 1.5)
    s2 = x[..., 6].clamp(0.01, 1.5)
    cov = x[..., 7].clamp(-0.9 * s1 * s2, 0.9 * s1 * s2)
    sig_d = (s1 * s1 + s2 * s2 - 2.0 * cov).clamp_min(1e-4).sqrt()
    scale = torch.where(q == 0, 0.35, torch.where(q == 1, 0.50, 0.70))
    eff_sig = (sig_d * scale).clamp(1e-4, 2.0)
    z = -gap / eff_sig
    p_flip = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    pdf = (-0.5 * z * z).exp() * 0.39894228
    voi = (eff_sig * pdf - gap * p_flip).clamp(0.0, 1.0)
    return dict(
        mean_rel_gap_delta=torch.zeros_like(eff_sig),
        std_rel_gap_delta=eff_sig,
        cov_top12=cov * scale * scale,
        q10=-1.2816 * eff_sig,
        q50=torch.zeros_like(eff_sig),
        q90=1.2816 * eff_sig,
        p_flip=p_flip,
        pred_gain=voi,
        pred_log_cost_us=torch.where(q == 0, 5.0, torch.where(q == 1, 5.2, 7.8)),
    )


def compute_metrics(pred, batch):
    d = batch["d_rel"]
    m, s = pred["mean_rel_gap_delta"], pred["std_rel_gap_delta"]
    nll = (0.5 * ((d - m) / s).pow(2) + s.log()).mean()
    pb = (
        pinball(pred["q10"], d, 0.10)
        + pinball(pred["q50"], d, 0.50)
        + pinball(pred["q90"], d, 0.90)
    ) / 3.0
    pf = pred["p_flip"].clamp(1e-5, 1.0 - 1e-5)
    brier = (pf - batch["flipped"]).pow(2).mean()
    bce = F.binary_cross_entropy(pf, batch["flipped"])
    gain_mse = (pred["pred_gain"] - batch["gain"]).pow(2).mean()
    gain_huber = F.smooth_l1_loss(pred["pred_gain"], batch["gain"], beta=0.1)
    cost_huber = F.smooth_l1_loss(pred["pred_log_cost_us"], batch["log_cost"], beta=0.5)
    cov_mse = (pred["cov_top12"] - batch["cov_emp"]).pow(2).mean()
    return dict(
        nll=float(nll),
        pinball=float(pb),
        brier=float(brier),
        bce=float(bce),
        gain_mse=float(gain_mse),
        gain_huber=float(gain_huber),
        cost_huber=float(cost_huber),
        cov_mse=float(cov_mse),
        composite_proper_score=float(nll + 3.0 * pb + bce + gain_huber),
    ), (nll, pb, bce + brier, cost_huber, gain_huber + 0.5 * cov_mse)


def train_one(kind, train_rows, cal_rows, dev, seed=16604, epochs=90):
    torch.manual_seed(seed)
    model = make_model(kind).to(dev)
    log_vars = nn.Parameter(torch.zeros(5, device=dev))
    opt = torch.optim.AdamW(
        list(model.parameters()) + [log_vars], lr=3e-3, weight_decay=2e-3
    )
    tr = pack_tensors(train_rows, dev)
    ca = pack_tensors(cal_rows, dev)
    best_cal = 1e9
    best_state = None
    N = tr["x"].size(0)
    bs = 128
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            sub = {k: v[idx] for k, v in tr.items()}
            opt.zero_grad(set_to_none=True)
            pred = model.forward_seq(sub["x"], sub["q"], sub["gain"])
            _, losses = compute_metrics(pred, sub)
            lv = log_vars.clamp(-4.0, 4.0)
            total = sum(
                0.5 * torch.exp(-lv[k]) * losses[k] + 0.5 * lv[k] for k in range(5)
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if ep % 3 == 2 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                p_ca = model.forward_seq(ca["x"], ca["q"], ca["gain"])
                m_ca, _ = compute_metrics(p_ca, ca)
                if m_ca["composite_proper_score"] < best_cal:
                    best_cal = m_ca["composite_proper_score"]
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model


def verify_rust_parity(kind, model, test_rows):
    bin_path = OUT / f"obs_{kind}.bin"
    export_qz166obs(bin_path, kind, model)
    sub = test_rows[:64]
    seq_payload = {
        "sequences": [
            [
                {
                    "x": [float(v) for v in r["x"][t]],
                    "q_id": int(r["q"][t]),
                    "feedback": float(r["gain"][t]),
                }
                for t in range(4)
            ]
            for r in sub
        ]
    }
    seq_file = OUT / f"parity_in_{kind}.json"
    seq_file.write_text(json.dumps(seq_payload))
    p = subprocess.run(
        [str(BIN), "--coevol166", "verify_parity", str(bin_path), str(seq_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    rust_out = json.loads(p.stdout)["sequences"]
    # Compare against PyTorch on CPU
    model_cpu = model.to("cpu").eval()
    bt = pack_tensors(sub, torch.device("cpu"))
    with torch.no_grad():
        py_out = model_cpu.forward_seq(bt["x"], bt["q"], bt["gain"])
    max_err = 0.0
    keys = (
        "mean_rel_gap_delta",
        "std_rel_gap_delta",
        "cov_top12",
        "q10",
        "q50",
        "q90",
        "p_flip",
        "pred_gain",
        "pred_log_cost_us",
        "sync_regime_score",
    )
    for i in range(len(sub)):
        for t in range(4):
            for k in keys:
                err = abs(float(py_out[k][i, t]) - float(rust_out[i][t][k]))
                if err > max_err:
                    max_err = err
    return dict(
        binary=str(bin_path),
        sequences=len(sub),
        max_abs_err=max_err,
        pass_parity=bool(max_err < 1e-5),
    )


def main():
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0, w0 = time.process_time() + ru0.ru_utime + ru0.ru_stime, time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_gpu0 = torch.cuda.Event(enable_timing=True)
    t_gpu1 = torch.cuda.Event(enable_timing=True)
    t_gpu0.record()

    all_seqs = load_cf_sequences()
    train_rows = [r for r in all_seqs if r["split"] == "train"]
    cal_rows = [r for r in all_seqs if r["split"] == "cal"]
    test_rows = [r for r in all_seqs if r["split"] == "test"]
    fams = sorted({r["family"] for r in all_seqs})
    print(
        f"LOADED seqs total={len(all_seqs)} train={len(train_rows)} cal={len(cal_rows)} test={len(test_rows)} fams={fams}",
        flush=True,
    )

    test_batch = pack_tensors(test_rows, dev)
    stat_pred = eval_stat_baseline(test_batch)
    stat_metrics, _ = compute_metrics(stat_pred, test_batch)

    kinds = ("mlp", "lstm", "lstm_res", "ctm", "plastic_ctm", "cmm_koopman")
    joint_results = {"stat": stat_metrics}
    parity_results = {}
    test_preds_np = {}

    for k in kinds:
        m = train_one(
            k, train_rows, cal_rows, dev, seed=16604 + KIND_ID[k] * 17, epochs=90
        )
        with torch.no_grad():
            p_te = m.forward_seq(test_batch["x"], test_batch["q"], test_batch["gain"])
            met, _ = compute_metrics(p_te, test_batch)
        joint_results[k] = met
        test_preds_np[k] = {
            "d_mean": p_te["mean_rel_gap_delta"].detach().cpu().numpy().reshape(-1),
            "gain": p_te["pred_gain"].detach().cpu().numpy().reshape(-1),
            "p_flip": p_te["p_flip"].detach().cpu().numpy().reshape(-1),
            "sync": p_te["sync_regime_score"].detach().cpu().numpy().reshape(-1),
        }
        parity_results[k] = verify_rust_parity(k, m, test_rows)
        print(
            f"OBS {k:12s} | nll={met['nll']:.4f} pb={met['pinball']:.4f} bce={met['bce']:.4f} "
            f"gain_mse={met['gain_mse']:.5f} parity={parity_results[k]['max_abs_err']:.2e}",
            flush=True,
        )

    # Partial predictive power test beyond LSTM (§7.2, P5):
    # Regress LSTM residual r_lstm = y - y_hat_lstm onto (CTM sync + pred) or (CMM-Koopman pred + sync) using cal->test split
    y_d = test_batch["d_rel"].cpu().numpy().reshape(-1)
    y_g = test_batch["gain"].cpu().numpy().reshape(-1)
    r_lstm_d = y_d - test_preds_np["lstm"]["d_mean"]
    r_lstm_g = y_g - test_preds_np["lstm"]["gain"]
    partial_beyond_lstm = {}
    rng = np.random.default_rng(16604)
    half = len(y_d) // 2
    for cand in ("plastic_ctm", "cmm_koopman", "lstm_res"):
        X_feat = np.column_stack(
            [
                np.ones_like(y_d),
                test_preds_np[cand]["d_mean"] - test_preds_np["lstm"]["d_mean"],
                test_preds_np[cand]["sync"],
                test_preds_np[cand]["gain"] - test_preds_np["lstm"]["gain"],
            ]
        )
        w_fit = np.linalg.lstsq(X_feat[:half], r_lstm_d[:half], rcond=None)[0]
        pred_r = X_feat[half:] @ w_fit
        sq_base = (r_lstm_d[half:]) ** 2
        sq_aug = (r_lstm_d[half:] - pred_r) ** 2
        diffs = sq_aug - sq_base  # negative = improvement
        boot = [
            float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))]))
            for _ in range(2000)
        ]
        u95 = float(np.quantile(boot, 0.95))
        partial_beyond_lstm[cand] = dict(
            base_lstm_resid_mse=float(np.mean(sq_base)),
            augmented_resid_mse=float(np.mean(sq_aug)),
            mse_diff=float(np.mean(diffs)),
            u95_one_sided=u95,
            significant_beyond_lstm=bool(u95 < 0.0),
        )
        print(
            f"PARTIAL_BEYOND_LSTM {cand:12s} | diff={np.mean(diffs):+.6f} u95={u95:+.6f} sig={u95 < 0}",
            flush=True,
        )

    # 7-Fold Leave-One-Game-Family-Out (LOFGO) zero-shot transfer (§15, P4)
    lofgo_models = ("mlp", "lstm_res", "plastic_ctm", "cmm_koopman")
    lofgo = {k: {} for k in ("stat",) + lofgo_models}
    for held_fam in fams:
        tr_f = [
            r for r in all_seqs if r["family"] != held_fam and r["split"] == "train"
        ]
        ca_f = [r for r in all_seqs if r["family"] != held_fam and r["split"] == "cal"]
        te_f = [r for r in all_seqs if r["family"] == held_fam]
        te_b = pack_tensors(te_f, dev)
        st_m, _ = compute_metrics(eval_stat_baseline(te_b), te_b)
        lofgo["stat"][held_fam] = st_m
        for k in lofgo_models:
            mf = train_one(
                k,
                tr_f,
                ca_f,
                dev,
                seed=16640 + fams.index(held_fam) * 31 + KIND_ID[k],
                epochs=65,
            )
            with torch.no_grad():
                pf = mf.forward_seq(te_b["x"], te_b["q"], te_b["gain"])
                fm, _ = compute_metrics(pf, te_b)
            lofgo[k][held_fam] = fm
            if k == "plastic_ctm":
                export_qz166obs(OUT / f"obs_lofgo_no_{held_fam}_plastic_ctm.bin", k, mf)
        print(
            f"LOFGO held={held_fam:10s} | stat_comp={st_m['composite_proper_score']:.3f} "
            f"lstm_res={lofgo['lstm_res'][held_fam]['composite_proper_score']:.3f} "
            f"p_ctm={lofgo['plastic_ctm'][held_fam]['composite_proper_score']:.3f} "
            f"cmm={lofgo['cmm_koopman'][held_fam]['composite_proper_score']:.3f}",
            flush=True,
        )

    lofgo_macro = {}
    for k, fd in lofgo.items():
        lofgo_macro[k] = dict(
            nll=float(np.mean([v["nll"] for v in fd.values()])),
            pinball=float(np.mean([v["pinball"] for v in fd.values()])),
            bce=float(np.mean([v["bce"] for v in fd.values()])),
            gain_mse=float(np.mean([v["gain_mse"] for v in fd.values()])),
            composite_proper_score=float(
                np.mean([v["composite_proper_score"] for v in fd.values()])
            ),
        )

    t_gpu1.record()
    torch.cuda.synchronize()
    gpu_s = float(t_gpu0.elapsed_time(t_gpu1) / 1000.0)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (time.process_time() + ru1.ru_utime + ru1.ru_stime) - c0
    wall_s = time.perf_counter() - w0

    # Read C02 Rust microbenchmark latency
    c02_v = json.loads((RUN / "native166" / "C02_VERIFY166.json").read_text())
    max_lat_us = c02_v["max_observer_us_per_tick"]
    max_parity = max(v["max_abs_err"] for v in parity_results.values())

    p4_held = bool(
        joint_results["lstm_res"]["nll"] < joint_results["stat"]["nll"]
        and joint_results["plastic_ctm"]["nll"] < joint_results["stat"]["nll"]
        and joint_results["lstm_res"]["pinball"]
        <= joint_results["mlp"]["pinball"] + 0.005
        and lofgo_macro["lstm_res"]["composite_proper_score"]
        < lofgo_macro["stat"]["composite_proper_score"]
        and lofgo_macro["plastic_ctm"]["composite_proper_score"]
        < lofgo_macro["stat"]["composite_proper_score"]
    )
    p5_held = bool(
        (
            partial_beyond_lstm["plastic_ctm"]["significant_beyond_lstm"]
            or partial_beyond_lstm["cmm_koopman"]["significant_beyond_lstm"]
        )
        and max_parity < 1e-5
        and max_lat_us < 25.0
    )

    # Identify best learned observer on held-out composite proper score
    best_obs = min(kinds, key=lambda k: joint_results[k]["composite_proper_score"])

    summary = dict(
        schema="origin166_exp_b_observers/v1",
        joint_test_metrics=joint_results,
        rust_parity=parity_results,
        max_rust_parity_err=max_parity,
        max_rust_latency_us=max_lat_us,
        partial_beyond_lstm=partial_beyond_lstm,
        lofgo_per_family=lofgo,
        lofgo_macro=lofgo_macro,
        best_learned_observer=best_obs,
        p4_held=p4_held,
        p5_held=p5_held,
        science_gpu_seconds=gpu_s,
        science_host_cpu_seconds=cpu_s,
        wall_seconds=wall_s,
    )
    (OUT / "OBSERVERS166.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXP_B_DONE",
        json.dumps(
            dict(
                best=best_obs,
                p4_held=p4_held,
                p5_held=p5_held,
                max_parity=max_parity,
                gpu_s=gpu_s,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
