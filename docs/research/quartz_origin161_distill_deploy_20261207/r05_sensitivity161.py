#!/usr/bin/env python3
"""R05 numerical check: which student/teacher disagreement predicts the low-budget regret gap?

For every lane, the Origin160 early-stopped students (rows 4,096, three seeds) of width 2 and 32 are
evaluated on the 256 Origin159 test positions (numpy forward of the QZ139MLP files). Per root and
seed-averaged: policy KL(p32 || p2) on legal moves, top-1 disagreement, rank of the width-32 top move
in the width-2 ordering, absolute value difference |v2 - v32|. The target is the per-root typed-regret
difference (width 2 - width 32) at N = 32 and N = 128 from the Origin160 C07 frontier arrays.
Reported: Spearman correlations within lane (macro over families) and a standardised least-squares
fit of the regret difference on the four disagreement measures (pooled, lane-centred).
"""

import json
import struct
from pathlib import Path

import numpy as np

import engine161 as E

SEEDS = (1595101, 1595103, 1595107)


def load(path):
    raw = Path(path).read_bytes()
    assert raw[:8] == b"QZ139MLP"
    d, h, a = struct.unpack("<III", raw[8:20])
    w = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    o = 0

    def take(n, shape):
        nonlocal o
        out = w[o : o + n].reshape(shape)
        o += n
        return out

    w1 = take(h * d, (h, d))
    b1 = take(h, (h,))
    wp = take(a * h, (a, h))
    bp = take(a, (a,))
    wv = take(h, (h,))
    bv = take(1, ())
    assert o == w.size
    return w1, b1, wp, bp, wv, bv


def forward(model, x, mask):
    w1, b1, wp, bp, wv, bv = model
    z = np.maximum(x @ w1.T + b1, 0.0)
    logits = z @ wp.T + bp
    logits = np.where(mask, logits, -1e30)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits) * mask
    p /= p.sum(1, keepdims=True)
    v = np.tanh(z @ wv + bv)
    return p, v


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def lane_measures(lane):
    test = np.load(E.OUT159 / "data" / lane / "test.npz")
    actions = struct.unpack("<III", E.frozen_model(lane).read_bytes()[8:20])[2]
    legal = test["legal"]
    mask = np.zeros((legal.shape[0], actions), bool)
    rows = np.repeat(np.arange(legal.shape[0]), legal.shape[1])
    cols = legal.reshape(-1)
    ok = cols >= 0
    mask[rows[ok], cols[ok]] = True
    x = test["x"].astype(np.float64)
    folder = E.OUT160 / "models" / lane / "rows4096"
    kl, dis, rank, dv = [], [], [], []
    for s in SEEDS:
        p2, v2 = forward(load(folder / f"w2_F_r4096_es_s{s}.bin"), x, mask)
        p32, v32 = forward(load(folder / f"w32_F_r4096_es_s{s}.bin"), x, mask)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(
                p32 > 0, p32 * (np.log(p32) - np.log(np.maximum(p2, 1e-300))), 0.0
            )
        kl.append(term.sum(1))
        t32 = p32.argmax(1)
        dis.append((p2.argmax(1) != t32).astype(float))
        rank.append((p2 > p2[np.arange(len(t32)), t32][:, None]).sum(1).astype(float))
        dv.append(np.abs(v2 - v32))
    feats = {
        k: np.mean(v, 0)
        for k, v in (
            ("kl", kl),
            ("top1_disagree", dis),
            ("rank_of_teacher_top", rank),
            ("abs_value_diff", dv),
        )
    }
    meta = E.read(E.OUT160 / "frontier" / "r4096" / f"{lane}.json")
    arr = np.load(E.OUT160 / "frontier" / "r4096" / f"{lane}.npz")
    names = meta["models"]

    def per_root(h, j):
        idx = [names.index(f"w{h}_F_r4096_es_s{s}") for s in SEEDS]
        return arr["test__regret_typed"][idx, j, :].mean(0)

    gaps = {n: per_root(2, j) - per_root(32, j) for j, n in enumerate((32, 128))}
    assert len(gaps[32]) == x.shape[0]
    return feats, gaps


def main():
    lanes = E.lanes()
    per_lane, pooled_x, pooled_y = {}, {32: [], 128: []}, {32: [], 128: []}
    for lane in lanes:
        feats, gaps = lane_measures(lane)
        per_lane[lane] = {
            f"N{n}": {k: spearman(v, gaps[n]) for k, v in feats.items()}
            for n in (32, 128)
        }
        per_lane[lane]["means"] = {k: float(v.mean()) for k, v in feats.items()}
        for n in (32, 128):
            X = np.column_stack(
                [
                    feats[k]
                    for k in (
                        "kl",
                        "top1_disagree",
                        "rank_of_teacher_top",
                        "abs_value_diff",
                    )
                ]
            )
            X = X - X.mean(0)
            pooled_x[n].append(X)
            pooled_y[n].append(gaps[n] - gaps[n].mean())
    fam = {}
    for lane in lanes:
        fam.setdefault(E.family(lane), []).append(lane)
    macro = {}
    for n in (32, 128):
        macro[n] = {}
        for k in ("kl", "top1_disagree", "rank_of_teacher_top", "abs_value_diff"):
            vals = [
                np.nanmean([per_lane[l][f"N{n}"][k] for l in members])
                for members in fam.values()
            ]
            macro[n][k] = float(np.nanmean(vals))
    fits = {}
    for n in (32, 128):
        X = np.vstack(pooled_x[n])
        y = np.concatenate(pooled_y[n])
        sd = X.std(0)
        sd[sd == 0] = 1
        Z = X / sd
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        r2 = 1 - resid.var() / y.var()
        fits[n] = dict(
            standardised_beta=dict(
                zip(
                    ("kl", "top1_disagree", "rank_of_teacher_top", "abs_value_diff"),
                    map(float, beta),
                )
            ),
            r2=float(r2),
            roots=int(y.size),
        )
    clean = lambda o: (
        {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, dict)
        else (None if isinstance(o, float) and o != o else o)
    )
    macro, fits, per_lane = clean(macro), clean(fits), clean(per_lane)
    value = dict(
        schema="origin161_regret_sensitivity/v1",
        spearman_macro=macro,
        lane_centred_fit=fits,
        per_lane=per_lane,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "SENSITIVITY161.json", value)
    print("SENSITIVITY161", json.dumps(dict(spearman_macro=macro, fits=fits)))


if __name__ == "__main__":
    main()
