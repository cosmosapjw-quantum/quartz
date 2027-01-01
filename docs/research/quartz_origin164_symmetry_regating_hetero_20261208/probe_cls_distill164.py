#!/usr/bin/env python3
"""Origin164 R05 probe: Complementary Learning Systems (CLS) teacher-bias decomposition and
Mattar-Daw EVB KL surprise weighting statistics across REPAIR8_164 training rows (zero test access).

Writes RUN/probe164/CLS_DESIGN164.json.
"""

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
P161 = D.parent / "quartz_origin161_distill_deploy_20261207"
sys.path.insert(0, str(P161))
import train161 as T  # noqa: E402
import engine164 as E  # noqa: E402


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    lanes_out = {}
    for lane in E.REPAIR8_164:
        tr = T.labelled_rows(lane)
        tr_meta = (
            json.load(gzip.open(T.OUT159 / "data" / lane / "train.rows.json.gz", "rt"))
            + json.load(
                gzip.open(T.OUT160 / "data" / lane / "train2.rows.json.gz", "rt")
            )
        )[: T.ROWS]
        par = np.array([len(m["history"]) % 2 for m in tr_meta], dtype=np.int64)
        w, _, _ = T.read_model(E.frozen_model(lane))
        x = tr["x"].astype(np.float64)
        z = np.maximum(x @ w["w1"].T + w["b1"], 0.0)
        logits = z @ w["wp"].T + w["bp"]
        vp = np.tanh(z @ w["wv"] + w["bv"])
        ok = tr["legal"] >= 0
        g = np.where(
            ok, np.take_along_axis(logits, np.where(ok, tr["legal"], 0), 1), -1e30
        )
        g -= g.max(1, keepdims=True)
        ep = np.where(ok, np.exp(g), 0.0)
        prior = ep / np.maximum(ep.sum(1, keepdims=True), 1e-12)
        P = tr["P"].astype(np.float64)
        # D_KL(P_MCTS || prior_frozen)
        kl = np.where(
            P > 1e-12,
            P * (np.log(np.maximum(P, 1e-12)) - np.log(np.maximum(prior, 1e-12))),
            0.0,
        ).sum(1)
        w_evb = np.clip(1.0 + 0.5 * kl, 0.5, 3.0)
        v0 = float(tr["V"][par == 0].mean())
        v1 = float(tr["V"][par == 1].mean())
        vp0 = float(vp[par == 0].mean())
        vp1 = float(vp[par == 1].mean())
        lanes_out[lane] = dict(
            teacher_target_v0=v0,
            teacher_target_v1=v1,
            teacher_bias_floor_sq=float(0.5 * (v0**2 + v1**2)),
            frozen_pred_v0=vp0,
            frozen_pred_v1=vp1,
            frozen_pred_bias_sq=float(0.5 * (vp0**2 + vp1**2)),
            kl_mean=float(kl.mean()),
            kl_p90=float(np.percentile(kl, 90)),
            evb_weight_mean=float(w_evb.mean()),
            evb_weight_std=float(w_evb.std()),
        )
        print(
            f"CLS164 {lane:16s} bias_sq={lanes_out[lane]['teacher_bias_floor_sq']:.4f} "
            f"kl_mean={kl.mean():.3f} evb_w={w_evb.mean():.3f}+-{w_evb.std():.3f}",
            flush=True,
        )
    res = dict(
        schema="origin164_cls_design/v1",
        beta_evb=0.5,
        evb_clip=[0.5, 3.0],
        student_widths=[8, 16],
        seeds=[1595101, 1595103, 1595107],
        arms=["frozen_teacher", "repaired_teacher", "repaired_evb"],
        total_student_models=len(E.REPAIR8_164) * 2 * 3 * 3,
        lanes=lanes_out,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe164" / "CLS_DESIGN164.json", res)
    print("CLS_DESIGN164_OK", res["total_student_models"], flush=True)


if __name__ == "__main__":
    main()
