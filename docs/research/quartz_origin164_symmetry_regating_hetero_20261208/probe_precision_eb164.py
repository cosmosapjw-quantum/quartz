#!/usr/bin/env python3
"""Origin164 R04 probe: calibrate the lane-universal Empirical-Bayes / basal-ganglia striatal
precision-weighted root tie rule strictly on calibration roots (cal 0..127, ZERO test access).

S_i^EB(n*) = ((n* - 1) / (n* - 1 + kappa0)) * Q_i
           + (kappa0 / (n* - 1 + kappa0)) * (Q_bar_T + c_prior * ln(max(P_i, 1e-6)))

At n* <= 1, (n* - 1) == 0, so S_i^EB is strictly monotone in P_i (identical to prior/hybrid).
At n* >= 2, S_i^EB smoothly arbitrates between sample-precision Q_i and cortical habit log-prior.
Writes RUN/probe164/PRECISION_EB_CAL164.json.
"""

import concurrent.futures
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
P161 = D.parent / "quartz_origin161_distill_deploy_20261207"
sys.path.insert(0, str(P161))
import train161 as T  # noqa: E402
import engine164 as E  # noqa: E402

KAPPA_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
CPRIOR_GRID = (0.01, 0.02, 0.05, 0.10, 0.20)
EPS_P = 1e-6


def prior_probs_for_row(w, x_row, scores):
    z = np.maximum(x_row.astype(np.float64) @ w["w1"].T + w["b1"], 0.0)
    logits = z @ w["wp"].T + w["bp"]
    pidxs = [int(s["policy_idx"]) for s in scores]
    # Count alias multiplicity per policy_idx (exact match to hetero139_nn.rs aliasmass)
    counts = {}
    for pi in pidxs:
        counts[pi] = counts.get(pi, 0) + 1
    uniq = sorted(counts.keys())
    u_logits = np.array([logits[pi] for pi in uniq], dtype=np.float64)
    u_logits -= u_logits.max()
    u_exp = np.exp(u_logits)
    u_prob = u_exp / u_exp.sum()
    p_by_idx = {pi: float(pr / counts[pi]) for pi, pr in zip(uniq, u_prob)}
    return {int(s["move_id"]): p_by_idx[int(s["policy_idx"])] for s in scores}


def eval_lane_cal(lane):
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY163,
        E.BINARY163_SHA,
        extra_env={"QUARTZ163_V4": "1", "QUARTZ162_TIE": "last"},
    )
    rows = json.load(
        gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
    )[:128]
    cal_npz = np.load(E.OUT159 / "data" / lane / "calibration.npz")
    cal_x = cal_npz["x"][:128]
    ref = json.load(gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt"))[
        "records"
    ]
    model = E.repaired163_model(lane)
    w, _, _ = T.read_model(model)
    log = E.RUN / "probe164" / "cal_eb_logs" / f"{lane}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    n = E.Native(log)
    roots = []
    try:
        for i, row in enumerate(rows):
            n.open(lane, row["history"])
            sd = E.seed("r04_cal_eb", lane, i, 32)
            sr = n.fixed(model, 32, sd, scores=True)
            n.forget()
            dec = sr["memory"]["origin162"]["decision"]
            overridden = bool(dec["overridden"])
            native_mv = int(sr["chosen"]["move_id"])
            scores = sr.get("root_action_scores") or []
            if not scores:
                continue
            pmap = prior_probs_for_row(w, cal_x[i], scores)
            top_n = max(int(s["visits"]) for s in scores)
            tied = [
                (
                    int(s["move_id"]),
                    float(pmap[int(s["move_id"])]),
                    int(s["visits"]),
                    float(s["q"]) if int(s["visits"]) > 0 else None,
                )
                for s in scores
                if int(s["visits"]) == top_n
            ]
            rmap = {
                int(t["move_id"]): float(t["qhat"]) for t in ref[i]["proxy"]["typed"]
            }
            qstar = float(ref[i]["proxy"]["qstar"])
            roots.append(
                dict(
                    overridden=overridden,
                    native_mv=native_mv,
                    top_n=int(top_n),
                    tied=tied,
                    rmap=rmap,
                    qstar=qstar,
                )
            )
    finally:
        n.close()
    return lane, roots


def pick_eb(tied, top_n, kappa0, c_prior):
    if top_n <= 1:
        return max(tied, key=lambda t: (t[1], -t[0]))[0]
    qs = [t[3] for t in tied if t[3] is not None]
    q_bar = sum(qs) / len(qs) if qs else 0.0
    alpha = (top_n - 1.0) / (top_n - 1.0 + kappa0)
    best = None
    best_key = None
    for mv, p, nv, q in tied:
        qv = q if q is not None else -1e9
        score = alpha * qv + (1.0 - alpha) * (q_bar + c_prior * math.log(max(p, EPS_P)))
        key = (score, p, -mv)
        if best_key is None or key > best_key:
            best_key = key
            best = mv
    return best


def pick_rule(root, mode, kappa0=1.0, c_prior=0.05):
    if root["overridden"]:
        return root["native_mv"]
    tied = root["tied"]
    top_n = root["top_n"]
    if mode == "last":
        return root["native_mv"]
    if mode == "prior":
        return max(tied, key=lambda t: (t[1], -t[0]))[0]
    if mode == "q":
        return max(
            tied, key=lambda t: (t[3] if t[3] is not None else -1e9, t[1], -t[0])
        )[0]
    if mode == "hybrid":
        return pick_rule(root, "q" if top_n >= 2 else "prior")
    if mode == "eb":
        return pick_eb(tied, top_n, kappa0, c_prior)
    raise ValueError(mode)


def regret_of(root, mv):
    q = root["rmap"].get(mv, min(root["rmap"].values()))
    return root["qstar"] - q


def macro6(lane_vals):
    by_fam = {}
    for l, v in lane_vals.items():
        by_fam.setdefault(E.family(l), []).append(v)
    fam_means = {f: float(np.mean(vs)) for f, vs in by_fam.items()}
    return float(np.mean(list(fam_means.values()))), fam_means


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    all_roots = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        for lane, roots in pool.map(eval_lane_cal, E.lanes()):
            all_roots[lane] = roots
    base_reg = {}
    for mode in ("last", "prior", "q", "hybrid"):
        lv = {
            l: float(np.mean([regret_of(r, pick_rule(r, mode)) for r in rs]))
            for l, rs in all_roots.items()
        }
        m6, fm = macro6(lv)
        base_reg[mode] = dict(macro6=m6, families=fm)
    tie2_total = sum(
        1
        for rs in all_roots.values()
        for r in rs
        if not r["overridden"] and len(r["tied"]) >= 2 and r["top_n"] >= 2
    )
    tie2_4_total = sum(
        1
        for rs in all_roots.values()
        for r in rs
        if not r["overridden"] and len(r["tied"]) >= 2 and 2 <= r["top_n"] <= 4
    )
    grid = []
    for k0 in KAPPA_GRID:
        for cp in CPRIOR_GRID:
            lv = {}
            diff_hyb = 0
            for l, rs in all_roots.items():
                regs = []
                for r in rs:
                    m_eb = pick_rule(r, "eb", k0, cp)
                    m_hyb = pick_rule(r, "hybrid")
                    if m_eb != m_hyb:
                        diff_hyb += 1
                    regs.append(regret_of(r, m_eb))
                lv[l] = float(np.mean(regs))
            m6, fm = macro6(lv)
            grid.append(
                dict(
                    kappa0=k0,
                    c_prior=cp,
                    macro6=m6,
                    delta_vs_last=m6 - base_reg["last"]["macro6"],
                    delta_vs_hybrid=m6 - base_reg["hybrid"]["macro6"],
                    flips_vs_hybrid=diff_hyb,
                    families=fm,
                )
            )
    active = [g for g in grid if g["flips_vs_hybrid"] >= 5]
    best = min(
        active if active else grid,
        key=lambda g: (g["macro6"], g["kappa0"], g["c_prior"]),
    )
    res = dict(
        schema="origin164_precision_eb_cal/v1",
        split="cal0_127_only_zero_test_access",
        lanes_evaluated=len(all_roots),
        total_cal_roots=sum(len(v) for v in all_roots.values()),
        tie_ge2_roots=tie2_total,
        tie_2_to_4_roots=tie2_4_total,
        baselines=base_reg,
        selected_universal=best,
        grid=grid,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe164" / "PRECISION_EB_CAL164.json", res)
    print(
        "PRECISION_EB_CAL164_OK",
        f"last={base_reg['last']['macro6']:.5f}",
        f"hybrid={base_reg['hybrid']['macro6']:.5f}",
        f"eb(k={best['kappa0']},c={best['c_prior']})={best['macro6']:.5f}",
        f"flips_vs_hyb={best['flips_vs_hybrid']}",
        f"tie2={tie2_total} tie2_4={tie2_4_total}",
        flush=True,
    )


if __name__ == "__main__":
    main()
