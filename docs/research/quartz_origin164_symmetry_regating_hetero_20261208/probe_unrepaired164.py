#!/usr/bin/env python3
"""Origin164 R01 probe: audit all 15 unrepaired lanes on train (4,096) and cal 0..127 (zero test access).

Computes Curie-Weiss magnetization order parameters (m_plus, m_minus), tanh saturation rates,
static-logit variance share, top-1 concentration, and verifies the frozen pre-registered repair
trigger selecting REPAIR8_164. Writes RUN/probe164/UNREPAIRED_DIAG164.json.
"""

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
P161 = D.parent / "quartz_origin161_distill_deploy_20261207"
P162 = D.parent / "quartz_origin162_decision_rule_20261208"
P163 = D.parent / "quartz_origin163_fanout_gate_lazy_20261208"
sys.path.insert(0, str(P161))
import train161 as T  # noqa: E402
import engine164 as E  # noqa: E402

FLIP_ELIGIBLE = {
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "go9_kr",
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku7",
    "gomoku9",
    "gomoku15_caro",
    "gomoku15_free",
    "gomoku15_omok",
    "gomoku15_renju",
    "gomoku15_std",
    "rapfi15",
}


def split_audit(w, actions, rows, meta, lane):
    n = len(rows["x"])
    par = np.array([len(r["history"]) % 2 for r in meta[:n]], dtype=np.int64)
    x = rows["x"].astype(np.float64)
    z = np.maximum(x @ w["w1"].T + w["b1"], 0.0)
    logits = z @ w["wp"].T + w["bp"]
    v_pred = np.tanh(z @ w["wv"] + w["bv"])
    ok = rows["legal"] >= 0
    g = np.where(
        ok, np.take_along_axis(logits, np.where(ok, rows["legal"], 0), 1), -1e30
    )
    top_act = rows["legal"][np.arange(n), g.argmax(1)]
    pass_id = (
        actions - 1 if (lane.startswith("go") and not lane.startswith("gomoku")) else -1
    )
    out = {}
    for p in (0, 1):
        m = par == p
        vp = v_pred[m]
        Lp = logits[m]
        mean_L = Lp.mean(0, keepdims=True)
        static_var = float(mean_L.var() / (Lp.var() + 1e-12))
        ta = top_act[m]
        vals, cnts = np.unique(ta, return_counts=True)
        out[f"p{p}"] = dict(
            rows=int(m.sum()),
            v_pred_mean=float(vp.mean()),
            v_pred_std=float(vp.std()),
            v_sat95_share=float((np.abs(vp) > 0.95).mean()),
            v_tgt_mean=float(rows["V"][m].mean()),
            kv_mean=float(rows["KV"][m].mean()),
            static_logit_var_share=static_var,
            unique_top1_actions=int(len(vals)),
            top1_share=float(cnts.max() / len(ta)),
            pass_top1_share=float((ta == pass_id).mean()) if pass_id >= 0 else None,
        )
    m0 = out["p0"]["v_pred_mean"]
    m1 = out["p1"]["v_pred_mean"]
    out["order_params"] = dict(
        m_plus=0.5 * (m0 + m1),
        m_minus=0.5 * (m0 - m1),
        max_abs_m=max(abs(m0), abs(m1)),
        same_sign=bool(m0 * m1 > 0.0),
        abs_sum_m=abs(m0 + m1),
        sat95_max=max(out["p0"]["v_sat95_share"], out["p1"]["v_sat95_share"]),
    )
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    l162 = E.read(P162 / "LANES162.json")["lanes"]
    l163 = E.read(P163 / "LANES163.json")["lanes"]
    unrepaired = [l for l in E.lanes() if l not in E.REPAIR8_163]
    out_lanes = {}
    triggered = []
    for lane in unrepaired:
        w, hid, actions = T.read_model(E.frozen_model(lane))
        tr_rows = T.labelled_rows(lane)
        tr_meta = (
            json.load(gzip.open(T.OUT159 / "data" / lane / "train.rows.json.gz", "rt"))
            + json.load(
                gzip.open(T.OUT160 / "data" / lane / "train2.rows.json.gz", "rt")
            )
        )[: T.ROWS]
        cal_rows = T.sparse_rows(T.OUT159 / "data" / lane / "calibration.npz", 0, 128)
        cal_meta = json.load(
            gzip.open(T.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )[:128]
        tr_a = split_audit(w, actions, tr_rows, tr_meta, lane)
        cal_a = split_audit(w, actions, cal_rows, cal_meta, lane)
        gv4_163 = float(l163[lane]["games"]["V4_rep_vs_V2_frozen32_23"]["score"])
        ghyb_163 = float(l163[lane]["games"]["V2hybrid_rep_vs_V2_rep_23"]["score"])
        fo32_162 = float(l162[lane]["ties"]["32"]["one_visit_share"])
        flip_ok = lane in FLIP_ELIGIBLE
        op = tr_a["order_params"]
        reasons = []
        if gv4_163 < 0.45:
            reasons.append("gV4_163_below_0.45")
        if op["max_abs_m"] >= 0.50:
            reasons.append("value_side_saturation_ge_0.50")
        if flip_ok and op["same_sign"] and op["abs_sum_m"] >= 0.35:
            reasons.append("same_sign_two_sided_bias_ge_0.35")
        trig = bool(reasons)
        if trig:
            triggered.append(lane)
        out_lanes[lane] = dict(
            family=E.family(lane),
            hidden=int(hid),
            actions=int(actions),
            flip_eligible=flip_ok,
            frozen_bin_sha256=E.sha(E.frozen_model(lane)),
            gV4_163=gv4_163,
            gHyb_163=ghyb_163,
            fo32_162=fo32_162,
            train=tr_a,
            cal0_127=cal_a,
            triggered=trig,
            trigger_reasons=reasons,
        )
        print(
            f"R01 {lane:17s} m0={tr_a['p0']['v_pred_mean']:+.3f} m1={tr_a['p1']['v_pred_mean']:+.3f} "
            f"sat95={op['sat95_max']:.3f} gV4={gv4_163:.3f} trig={trig} {reasons}",
            flush=True,
        )
    assert set(triggered) == set(E.REPAIR8_164), (triggered, E.REPAIR8_164)
    res = dict(
        schema="origin164_unrepaired_diag/v1",
        unrepaired_count=len(unrepaired),
        trigger_rule="gV4_163 < 0.45 OR max(|m0|,|m1|) >= 0.50 OR (flip_eligible AND m0*m1 > 0 AND |m0+m1| >= 0.35)",
        triggered_lanes=list(E.REPAIR8_164),
        lanes=out_lanes,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe164" / "UNREPAIRED_DIAG164.json", res)
    print("UNREPAIRED_DIAG164_OK", len(triggered), triggered, flush=True)


if __name__ == "__main__":
    main()
