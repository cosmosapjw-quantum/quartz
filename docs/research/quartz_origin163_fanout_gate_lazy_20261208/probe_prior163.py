#!/usr/bin/env python3
"""Origin163 R01 probe: test position dependence of the prior in go9_jp, go13_kr, the eight fan-out lanes,
and healthy comparators on training and calibration rows (no test-root selection).

Writes RUN/probe163/PRIOR_DIAG163.json.
"""

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
P161 = D.parent / "quartz_origin161_distill_deploy_20261207"
P156 = D.parent / "quartz_origin156_amortized_memory_20261205"
sys.path.insert(0, str(P161))
import train161 as T  # noqa: E402
import engine163 as E  # noqa: E402

LANES = (
    "go9_jp",
    "go9_cn",
    "go9_kr",
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
    "gomoku15_free",
    "chess",
)
GROUPS = (
    ("go9_cn", "go9_jp", "go9_kr"),
    ("go13_cn", "go13_jp", "go13_kr"),
    ("go19_cn", "go19_jp", "go19_kr"),
)


def split_stats(w, actions, rows, meta, lane):
    par = np.array([len(r["history"]) % 2 for r in meta[: len(rows["x"])]])
    x = rows["x"]
    z = np.maximum(x @ w["w1"].T + w["b1"], 0.0)
    logits = z @ w["wp"].T + w["bp"]
    ok = rows["legal"] >= 0
    g = np.where(
        ok, np.take_along_axis(logits, np.where(ok, rows["legal"], 0), 1), -1e30
    )
    top_act = rows["legal"][np.arange(len(x)), g.argmax(1)]
    pass_id = (
        actions - 1 if (lane.startswith("go") and not lane.startswith("gomoku")) else -1
    )
    out = {}
    for p in (0, 1):
        m = par == p
        xp = x[m]
        Lp = logits[m]
        norms = np.linalg.norm(xp, axis=1, keepdims=True)
        xn = xp / np.maximum(norms, 1e-12)
        cos = xn @ xn.T
        x_cos = float((cos.sum() - len(xp)) / max(1, len(xp) * (len(xp) - 1)))
        uniq_x = len({xp[i].tobytes() for i in range(len(xp))})
        xc = xp - xp.mean(0, keepdims=True)
        svals = np.linalg.svd(xc, compute_uv=False)
        eff_rank = int((svals > 1e-3 * svals[0]).sum()) if len(svals) else 0
        mean_L = Lp.mean(0, keepdims=True)
        static_var_share = float(mean_L.var() / (Lp.var() + 1e-12))
        Lc = Lp - Lp.mean(1, keepdims=True)
        Ln = Lc / np.maximum(np.linalg.norm(Lc, axis=1, keepdims=True), 1e-12)
        pair_lcorr = float(
            ((Ln @ Ln.T).sum() - len(Lp)) / max(1, len(Lp) * (len(Lp) - 1))
        )
        ta = top_act[m]
        vals, cnts = np.unique(ta, return_counts=True)
        order = np.argsort(-cnts)
        top3 = [[int(vals[i]), float(cnts[i] / len(ta))] for i in order[:3]]
        out[f"p{p}"] = dict(
            rows=int(m.sum()),
            unique_x=int(uniq_x),
            x_collisions=int(len(xp) - uniq_x),
            x_pairwise_cos=x_cos,
            x_centered_rank=eff_rank,
            static_logit_var_share=static_var_share,
            pairwise_logit_corr=pair_lcorr,
            unique_top1_actions=int(len(vals)),
            top1_share=float(cnts.max() / len(ta)),
            top3_share=float(cnts[order[:3]].sum() / len(ta)),
            top3_actions=top3,
            pass_top1_share=float((ta == pass_id).mean()) if pass_id >= 0 else None,
            kv_mean=float(rows["KV"][m].mean()),
            v_mean=float(rows["V"][m].mean()),
        )
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    fm = E.read(P156 / "FROZEN_MODELS156.json")["lanes"]
    lane_out = {}
    for lane in LANES:
        w, h, actions = T.read_model(T.FROZEN / f"{lane}.bin")
        tr_rows = T.labelled_rows(lane)
        tr_meta = json.load(
            gzip.open(T.OUT159 / "data" / lane / "train.rows.json.gz", "rt")
        ) + json.load(gzip.open(T.OUT160 / "data" / lane / "train2.rows.json.gz", "rt"))
        cal_rows = T.sparse_rows(T.OUT159 / "data" / lane / "calibration.npz", 0, 128)
        cal_meta = json.load(
            gzip.open(T.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )[:128]
        lane_out[lane] = dict(
            actions=int(actions),
            init_bin_sha256=fm[lane]["provenance"]["init.bin"]["sha256"],
            frozen_bin_sha256=E.sha(T.FROZEN / f"{lane}.bin"),
            train=split_stats(w, actions, tr_rows, tr_meta, lane),
            cal0_127=split_stats(w, actions, cal_rows, cal_meta, lane),
        )
    group_corr = {}
    for grp in GROUPS:
        ms = {l: T.read_model(T.FROZEN / f"{l}.bin")[0] for l in grp}
        l0, l1, l2 = grp
        entry = dict(
            init_sha_equal=len({fm[l]["provenance"]["init.bin"]["sha256"] for l in grp})
            == 1
        )
        for k in ("w1", "b1", "wp", "bp", "wv"):
            a, b, c = ms[l0][k].ravel(), ms[l1][k].ravel(), ms[l2][k].ravel()
            entry[k] = dict(
                corr_01=float(np.corrcoef(a, b)[0, 1]),
                corr_02=float(np.corrcoef(a, c)[0, 1]),
                corr_12=float(np.corrcoef(b, c)[0, 1]),
            )
        group_corr["__".join(grp)] = entry
    out = dict(
        schema="origin163_prior_diag/v1",
        lanes=lane_out,
        weight_correlations=group_corr,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe163" / "PRIOR_DIAG163.json", out)
    print(
        "PRIOR_DIAG163",
        len(lane_out),
        "go9_jp_p0_static",
        round(lane_out["go9_jp"]["cal0_127"]["p0"]["static_logit_var_share"], 3),
        "go13_kr_p1_pass",
        round(lane_out["go13_kr"]["cal0_127"]["p1"]["pass_top1_share"], 3),
        "go13_wp_corr",
        round(group_corr["go13_cn__go13_jp__go13_kr"]["wp"]["corr_02"], 5),
    )


if __name__ == "__main__":
    main()
