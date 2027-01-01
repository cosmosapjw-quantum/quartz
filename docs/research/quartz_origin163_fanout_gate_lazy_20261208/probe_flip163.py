#!/usr/bin/env python3
"""Origin163 R02 probe & shared helper: exact colour-flip feature partner x_flip for Go and Gomoku15 lanes,
verified against the stored native x256 vectors on all 4,096 training and 256 calibration rows of REPAIR8.

Writes RUN/probe163/FLIP_CHECK163.json when run as main.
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
sys.path.insert(0, str(P161))
import train161 as T  # noqa: E402
import engine163 as E  # noqa: E402

BOARD_N = {
    "go5_cn": 5,
    "go9_cn": 9,
    "go9_jp": 9,
    "go9_kr": 9,
    "go13_cn": 13,
    "go13_jp": 13,
    "go13_kr": 13,
    "go19_cn": 19,
    "go19_jp": 19,
    "go19_kr": 19,
    "gomoku15_caro": 15,
    "gomoku15_free": 15,
    "gomoku15_omok": 15,
    "gomoku15_renju": 15,
    "gomoku15_std": 15,
    "rapfi15": 15,
}


def bucket160(idx):
    idx = np.asarray(idx, dtype=np.uint64)
    k = idx + np.uint64(0x9E3779B97F4A7C15)
    k = (k ^ (k >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    k = (k ^ (k >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    k = k ^ (k >> np.uint64(31))
    b = (k % np.uint64(256)).astype(np.int64)
    neg = (k >> np.uint64(63)) != 0
    return b, neg


def color_plane_vec(n2):
    idx = np.arange(16 * n2, 17 * n2, dtype=np.uint64)
    b, neg = bucket160(idx)
    c = np.zeros(256, dtype=np.float64)
    np.add.at(c, b, np.where(neg, -1.0, 1.0))
    return c


def go_k_stones(n, history):
    """Exact nonzero count in planes 0..15 (current board + last 7 historical boards) for Go."""
    n2 = n * n
    board = [0] * n2
    ring = []  # stone counts of previous boards before each move (up to 7)
    side = 1
    nbrs = []
    for pos in range(n2):
        r, c = divmod(pos, n)
        ns = []
        if r > 0:
            ns.append(pos - n)
        if r + 1 < n:
            ns.append(pos + n)
        if c > 0:
            ns.append(pos - 1)
        if c + 1 < n:
            ns.append(pos + 1)
        nbrs.append(tuple(ns))

    def group_and_libs(start, color):
        stack = [start]
        seen = {start}
        has_lib = False
        while stack:
            u = stack.pop()
            for v in nbrs[u]:
                bv = board[v]
                if bv == 0:
                    has_lib = True
                elif bv == color and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen, has_lib

    stones = 0
    for mv in history:
        ring.append(stones)
        if len(ring) > 7:
            ring.pop(0)
        if mv < n2:
            board[mv] = side
            stones += 1
            opp = -side
            for v in nbrs[mv]:
                if board[v] == opp:
                    grp, lib = group_and_libs(v, opp)
                    if not lib:
                        for p in grp:
                            board[p] = 0
                        stones -= len(grp)
            # Suicide (if allowed under CN/KR rules)
            grp, lib = group_and_libs(mv, side)
            if not lib:
                for p in grp:
                    board[p] = 0
                stones -= len(grp)
        side = -side
    return stones + sum(ring)


def gomoku15_k_stones(history):
    """Exact nonzero count in planes 0..15 for Gomoku15 (no captures; recent_moves cap 7)."""
    m = len(history)
    # In gomoku15.rs: recent_moves holds up to 7 most recent moves (t=0..rank-1 -> rank planes);
    # older stones appear in all 8 planes (GOMOKU15_HISTORY_LEN=8).
    r = min(m, 7)
    return r * (r + 1) // 2 + 8 * max(0, m - 7)


def exact_k_stones(lane, history):
    n = BOARD_N[lane]
    if lane.startswith("go") and not lane.startswith("gomoku"):
        return go_k_stones(n, history)
    return gomoku15_k_stones(history)


def compute_flipped_x(lane, x, metas):
    """Given x (N, 256) float32 and row metas with 'history' and 'current_player', return:
    x_flip (N, 256) float32, parities (N,) int64 (0=Black/side+1, 1=White/side-1), max_int_err float."""
    n = BOARD_N[lane]
    n2 = n * n
    c_vec = color_plane_vec(n2)
    N = len(x)
    x64 = x.astype(np.float64)
    x_flip = np.zeros_like(x64)
    par = np.array([len(m["history"]) % 2 for m in metas[:N]], dtype=np.int64)
    max_err = 0.0
    for i in range(N):
        ks = exact_k_stones(lane, metas[i]["history"])
        is_black = par[i] == 0
        nz_cur = ks + (n2 if is_black else 0)
        nz_opp = ks + (0 if is_black else n2)
        norm_cur = np.sqrt(max(nz_cur / 256.0, 1.0))
        norm_opp = np.sqrt(max(nz_opp / 256.0, 1.0))
        y_raw = x64[i] * norm_cur
        y_int = np.round(y_raw)
        err = float(np.abs(y_raw - y_int).max())
        if err > max_err:
            max_err = err
        y_stones = y_int - c_vec if is_black else y_int
        y_opp = y_stones if is_black else (y_stones + c_vec)
        x_flip[i] = y_opp / norm_opp
    return x_flip.astype(np.float32), par, max_err


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    lanes162 = E.read(P162 / "LANES162.json")["lanes"]
    out_lanes = {}
    macro_ceiling = 0.0
    for lane in E.REPAIR8:
        tr = T.labelled_rows(lane)
        tr_meta = (
            json.load(gzip.open(T.OUT159 / "data" / lane / "train.rows.json.gz", "rt"))
            + json.load(
                gzip.open(T.OUT160 / "data" / lane / "train2.rows.json.gz", "rt")
            )
        )[: T.ROWS]
        cal = T.sparse_rows(T.OUT159 / "data" / lane / "calibration.npz")
        cal_meta = json.load(
            gzip.open(T.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )
        ref_cal = json.load(
            gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt")
        )["records"]
        xf_tr, par_tr, err_tr = compute_flipped_x(lane, tr["x"], tr_meta)
        xf_cal, par_cal, err_cal = compute_flipped_x(lane, cal["x"], cal_meta)
        # Round-trip check: flipping xf_tr back (by inverting parity) must recover tr["x"]
        n2 = BOARD_N[lane] ** 2
        c_vec = color_plane_vec(n2)
        rt_err = 0.0
        for i in range(len(tr_meta)):
            ks = exact_k_stones(lane, tr_meta[i]["history"])
            is_black = par_tr[i] == 0
            norm_cur = np.sqrt(max((ks + (n2 if is_black else 0)) / 256.0, 1.0))
            norm_opp = np.sqrt(max((ks + (0 if is_black else n2)) / 256.0, 1.0))
            y_opp = np.round(xf_tr[i].astype(np.float64) * norm_opp)
            y_back = (y_opp + c_vec) if is_black else (y_opp - c_vec)
            x_back = (y_back / norm_cur).astype(np.float32)
            rt_err = max(rt_err, float(np.abs(x_back - tr["x"][i]).max()))
        # Calibration centered V vs qstar correlation
        v_cal = cal["V"][:128].astype(np.float64).copy()
        qs_cal = np.array([r["proxy"]["qstar"] for r in ref_cal], dtype=np.float64)
        for p in (0, 1):
            m = par_cal[:128] == p
            v_cal[m] -= v_cal[m].mean()
            qs_cal[m] -= qs_cal[m].mean()
        hyb32 = lanes162[lane]["frozen_rule_effects"]["hybrid_N32"]
        fam_n = 9 if E.family(lane) == "go" else 8
        macro_ceiling += hyb32 / (6.0 * fam_n)
        out_lanes[lane] = dict(
            train_max_int_err=err_tr,
            cal_max_int_err=err_cal,
            roundtrip_max_err=rt_err,
            cal_vc_std=float(v_cal.std()),
            cal_vc_qstar_corr=float(np.corrcoef(v_cal, qs_cal)[0, 1]),
            frozen_hyb32_regret=hyb32,
            frozen_ov32=lanes162[lane]["ties"]["32"]["one_visit_share"],
        )
        print(
            "FLIP163",
            lane,
            f"err={err_tr:.2e} rt={rt_err:.2e} corr={out_lanes[lane]['cal_vc_qstar_corr']:.3f}",
            flush=True,
        )
    res = dict(
        schema="origin163_flip_check/v1",
        lanes=out_lanes,
        repair8_macro_v3h_N32_ceiling=macro_ceiling,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe163" / "FLIP_CHECK163.json", res)
    print("FLIP_CHECK163_DONE", f"ceiling={macro_ceiling:.5f}", flush=True)


if __name__ == "__main__":
    main()
