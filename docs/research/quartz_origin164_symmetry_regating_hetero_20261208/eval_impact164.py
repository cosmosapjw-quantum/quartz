#!/usr/bin/env python3
"""Origin164 C07: Held-out evaluation of the C04 GPU small-NN CLS training impact study (R05, P5a).

Evaluates deployed w8 and w16 compact models (frozen_teacher vs repaired_teacher vs repaired_evb)
on held-out test 0..255 across all 8 REPAIR8_164 lanes:
  1) Held-out policy cross-entropy against neutral 512-visit test targets AND frozen reference;
  2) Value parity magnetization |m0| + |m1| and saturation |v| > 0.95;
  3) Native N=32 search fan-out share (n* <= 1) and override-corrected typed regret.
Writes RUN/learning164/IMPACT_EVAL164.json.
"""

import concurrent.futures
import gzip
import json
import multiprocessing
import struct
import time
from pathlib import Path

import numpy as np

import engine164 as E

WIDTHS = (8, 16)
REGIMES = ("frozen_teacher", "repaired_teacher", "repaired_evb")


def read_mlp(path):
    raw = Path(path).read_bytes()
    in_d, hid_d, n_act = struct.unpack_from("<III", raw, 8)
    off = 20

    def rd(cnt):
        nonlocal off
        a = np.frombuffer(raw, dtype=np.float32, count=cnt, offset=off).astype(
            np.float64
        )
        off += 4 * cnt
        return a

    w1 = rd(hid_d * in_d).reshape(hid_d, in_d)
    b1 = rd(hid_d)
    wp = rd(n_act * hid_d).reshape(n_act, hid_d)
    bp = rd(n_act)
    wv = rd(hid_d)
    bv = rd(1)[0]
    return dict(w1=w1, b1=b1, wp=wp, bp=bp, wv=wv, bv=bv)


def eval_impact_lane(lane):
    E.protocol_log("lifetime")
    b164 = E.read(E.RUN / "native164" / "BUILD164.json")["sha256"]
    E.bind_binary(
        E.BINARY164,
        b164,
        kernel="transposed",
        extra_env={
            "QUARTZ161_V2": "1",
            "QUARTZ163_TT_REUSE": "1",
            "QUARTZ162_TIE": "last",
        },
    )
    rows = json.load(gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt"))
    ref = json.load(gzip.open(E.OUT159 / "reference" / f"{lane}.json.gz", "rt"))[
        "records"
    ]
    test_npz = np.load(E.OUT159 / "data" / lane / "test.npz")
    x = test_npz["x"].astype(np.float64)
    legal = test_npz["legal"].astype(np.int64)
    ok = legal >= 0
    P_ref = np.where(ok, test_npz["policy"], 0.0).astype(np.float64)
    P_ref /= np.maximum(P_ref.sum(1, keepdims=True), 1e-12)
    par = np.array([len(r["history"]) % 2 for r in rows], dtype=np.int64)

    out = {}
    imp_dir = E.RUN / "models164" / "impact_students"
    native = E.Native(E.RUN / "learning164" / "logs" / f"impact_{lane}.jsonl")
    cpu0 = time.process_time_ns()
    try:
        # First generate neutral 256-visit repaired32 test target policy on test 0..255 so CE is also checked vs repaired teacher
        rep32 = str(E.RUN / "models164" / "repaired" / f"{lane}.bin")
        # Evaluate all 6 compact checkpoints (2 widths x 3 regimes)
        models = [
            (f"{reg}_w{w}", str(imp_dir / f"{reg}_w{w}" / f"{lane}.bin"))
            for w in WIDTHS
            for reg in REGIMES
        ]
        search_stats = {
            name: dict(fanout=[], reg_hyb=[], top_v=[]) for name, _ in models
        }
        # Compute forward-pass policy CE (vs both P_ref and repaired-teacher softmax) and parity value stats
        w_rep32 = read_mlp(rep32)
        z_t = np.maximum(0.0, x @ w_rep32["w1"].T + w_rep32["b1"])
        lt = z_t @ w_rep32["wp"].T + w_rep32["bp"]
        gt = np.where(ok, np.take_along_axis(lt, np.where(ok, legal, 0), 1), -1e30)
        gt -= gt.max(1, keepdims=True)
        et = np.where(ok, np.exp(gt), 0.0)
        P_rep_teacher = et / np.maximum(et.sum(1, keepdims=True), 1e-12)

        fwd_stats = {}
        for name, mpath in models:
            wm = read_mlp(mpath)
            z = np.maximum(0.0, x @ wm["w1"].T + wm["b1"])
            logits = z @ wm["wp"].T + wm["bp"]
            vp = np.tanh(z @ wm["wv"] + wm["bv"])
            g = np.where(
                ok, np.take_along_axis(logits, np.where(ok, legal, 0), 1), -1e30
            )
            g -= g.max(1, keepdims=True)
            lse = np.log(
                np.maximum(np.where(ok, np.exp(g), 0.0).sum(1, keepdims=True), 1e-30)
            )
            logp = g - lse
            ce_vs_rep = float(-(P_rep_teacher * np.where(ok, logp, 0.0)).sum(1).mean())
            ce_vs_old = float(-(P_ref * np.where(ok, logp, 0.0)).sum(1).mean())
            v0 = float(vp[par == 0].mean())
            v1 = float(vp[par == 1].mean())
            fwd_stats[name] = dict(
                test_ce_vs_repaired_prior=ce_vs_rep,
                test_ce_vs_old_target=ce_vs_old,
                test_v_mean_p0=v0,
                test_v_mean_p1=v1,
                test_parity_bias_l1=abs(v0) + abs(v1),
                test_sat95_share=float((np.abs(vp) > 0.95).mean()),
            )
        # Native N=32 search fan-out & regret on test 0..255
        for idx, row in enumerate(rows):
            proxy = ref[idx]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            native.open(lane, row["history"], features=False)
            for name, mpath in models:
                r = native.fixed(
                    mpath, 32, E.seed("impact_eval164", lane, row["id"], 32)
                )
                rep = r["memory"]["origin162"]["decision"]
                ov = bool(rep["overridden"])
                mh = rep["native"] if ov else rep["hybrid"]
                search_stats[name]["fanout"].append(1 if rep["top"] <= 1 else 0)
                search_stats[name]["top_v"].append(int(rep["top"]))
                search_stats[name]["reg_hyb"].append(proxy["qstar"] - qhat[mh])
            native.forget()
    finally:
        life = native.close()

    for name, _ in models:
        out[name] = dict(
            **fwd_stats[name],
            test_fanout_N32=float(np.mean(search_stats[name]["fanout"])),
            test_median_top_N32=float(np.median(search_stats[name]["top_v"])),
            test_frozen_ref_regret_hyb_N32=float(
                np.mean(search_stats[name]["reg_hyb"])
            ),
        )
    print(
        f"IMPACT_EVAL164 {lane:15s} w8: bias({out['frozen_teacher_w8']['test_parity_bias_l1']:.3f}->{out['repaired_evb_w8']['test_parity_bias_l1']:.3f}) "
        f"fo({out['frozen_teacher_w8']['test_fanout_N32']:.3f}->{out['repaired_evb_w8']['test_fanout_N32']:.3f}) | "
        f"w16: bias({out['frozen_teacher_w16']['test_parity_bias_l1']:.3f}->{out['repaired_evb_w16']['test_parity_bias_l1']:.3f}) "
        f"fo({out['frozen_teacher_w16']['test_fanout_N32']:.3f}->{out['repaired_evb_w16']['test_fanout_N32']:.3f})",
        flush=True,
    )
    return dict(
        lane=lane,
        models=out,
        allin_cpu_ns=(time.process_time_ns() - cpu0) + life["cpu_ns"],
        life=life,
    )


def main():
    (E.RUN / "learning164" / "logs").mkdir(parents=True, exist_ok=True)

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=8, mp_context=ctx
        ) as pool:
            return list(pool.map(eval_impact_lane, list(E.REPAIR8_164)))

    recs, cost = E.invocation_cost(run)
    by_lane = {r["lane"]: r["models"] for r in recs}
    agg = {}
    for w in WIDTHS:
        for reg in REGIMES:
            k = f"{reg}_w{w}"
            agg[k] = dict(
                mean_ce_vs_repaired_prior=float(
                    np.mean(
                        [
                            by_lane[l][k]["test_ce_vs_repaired_prior"]
                            for l in E.REPAIR8_164
                        ]
                    )
                ),
                mean_parity_bias_l1=float(
                    np.mean(
                        [by_lane[l][k]["test_parity_bias_l1"] for l in E.REPAIR8_164]
                    )
                ),
                mean_sat95_share=float(
                    np.mean([by_lane[l][k]["test_sat95_share"] for l in E.REPAIR8_164])
                ),
                mean_fanout_N32=float(
                    np.mean([by_lane[l][k]["test_fanout_N32"] for l in E.REPAIR8_164])
                ),
            )
    out = dict(
        schema="origin164_cls_impact_eval/v1",
        lanes=by_lane,
        aggregate=agg,
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "learning164" / "IMPACT_EVAL164.json", out)
    E.write(
        E.RUN / "cost164" / f"impact_eval-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(schema="origin164_command_cost/v1", command="impact_eval", cost=cost),
    )
    print("IMPACT_EVAL164_DONE", json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
