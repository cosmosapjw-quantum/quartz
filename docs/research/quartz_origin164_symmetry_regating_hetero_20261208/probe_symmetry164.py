#!/usr/bin/env python3
"""Origin164 R02 probe & shared helper: exact colour-flip partner x_flip for all Go & Gomoku lanes
(including gomoku7 and gomoku9), plus exact Omok/Renju Black forbidden-move twin mask.

Writes RUN/probe164/SYMMETRY_CHECK164.json when run as main.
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
    n2 = n * n
    board = [0] * n2
    ring = []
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
            grp, lib = group_and_libs(mv, side)
            if not lib:
                for p in grp:
                    board[p] = 0
                stones -= len(grp)
        side = -side
    return stones + sum(ring)


def gomoku15_k_stones(history):
    m = len(history)
    r = min(m, 7)
    return r * (r + 1) // 2 + 8 * max(0, m - 7)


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
    "gomoku7": 7,
    "gomoku9": 9,
    "gomoku15_caro": 15,
    "gomoku15_free": 15,
    "gomoku15_omok": 15,
    "gomoku15_renju": 15,
    "gomoku15_std": 15,
    "rapfi15": 15,
}
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def exact_k_stones(lane, history):
    n = BOARD_N[lane]
    if lane.startswith("go") and not lane.startswith("gomoku"):
        return go_k_stones(n, history)
    # Both src/games/gomoku.rs (gomoku7, gomoku9) and src/games/gomoku15.rs use HISTORY_LEN=8 (7 recent moves)
    return gomoku15_k_stones(history)


def compute_flipped_x(lane, x, metas):
    """Given x (N, 256) float32 and row metas with 'history', return (x_flip, parities, max_int_err)."""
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


def _count_dir(board, r, c, dr, dc, val, n=15):
    cnt = 0
    rr, cc = r + dr, c + dc
    while 0 <= rr < n and 0 <= cc < n and board[rr * n + cc] == val:
        cnt += 1
        rr += dr
        cc += dc
    return cnt


def _makes_exact5_or_overline(board, pos, val, n=15):
    r, c = divmod(pos, n)
    board[pos] = val
    has5 = False
    has_over = False
    for dr, dc in DIRS:
        tot = (
            1
            + _count_dir(board, r, c, dr, dc, val, n)
            + _count_dir(board, r, c, -dr, -dc, val, n)
        )
        if tot == 5:
            has5 = True
        elif tot >= 6:
            has_over = True
    board[pos] = 0
    return has5, has_over


def _is_four_in_dir(board, r, c, dr, dc, val, n=15):
    # After placing val at (r,c), check if any empty cell along this line completes exact-5 for val
    for sign in (1, -1):
        rr, cc = r + sign * dr, c + sign * dc
        steps = 0
        while 0 <= rr < n and 0 <= cc < n and steps < 5:
            p = rr * n + cc
            if board[p] == 0:
                h5, _ = _makes_exact5_or_overline(board, p, val, n)
                if h5:
                    return True
                break
            elif board[p] != val:
                break
            rr += sign * dr
            cc += sign * dc
            steps += 1
    return False


def _is_open_three_in_dir(board, r, c, dr, dc, val, n=15):
    # Placing val at (r,c) forms an open-3 in (dr,dc) if there is an empty cell on this line
    # where placing val creates a straight open-4 (two distinct exact-5 winning continuations).
    for sign in (1, -1):
        rr, cc = r + sign * dr, c + sign * dc
        steps = 0
        while 0 <= rr < n and 0 <= cc < n and steps < 4:
            p = rr * n + cc
            if board[p] == 0:
                board[p] = val
                wins = 0
                # scan empty spots on same line within 5 of (r,c)
                for s2 in (1, -1):
                    r2, c2 = r + s2 * dr, c + s2 * dc
                    st2 = 0
                    while 0 <= r2 < n and 0 <= c2 < n and st2 < 5:
                        p2 = r2 * n + c2
                        if board[p2] == 0:
                            h5, _ = _makes_exact5_or_overline(board, p2, val, n)
                            if h5:
                                wins += 1
                            break
                        elif board[p2] != val:
                            break
                        r2 += s2 * dr
                        c2 += s2 * dc
                        st2 += 1
                board[p] = 0
                if wins >= 2:
                    return True
                break
            elif board[p] != val:
                break
            rr += sign * dr
            cc += sign * dc
            steps += 1
    return False


def is_black_forbidden(board, pos, variant):
    """Exact Black forbidden check (Omok: overline + double-3; Renju: overline + double-3 + double-4).
    Exact-5 wins are exempt from forbidden-move penalty."""
    if board[pos] != 0:
        return True
    has5, has_over = _makes_exact5_or_overline(board, pos, 1, 15)
    if has5:
        return False
    if has_over:
        return True
    r, c = divmod(pos, 15)
    board[pos] = 1
    fours = 0
    open_threes = 0
    for dr, dc in DIRS:
        if _is_four_in_dir(board, r, c, dr, dc, 1, 15):
            fours += 1
        elif _is_open_three_in_dir(board, r, c, dr, dc, 1, 15):
            open_threes += 1
    board[pos] = 0
    if open_threes >= 2:
        return True
    if variant == "gomoku15_renju" and fours >= 2:
        return True
    return False


def swapped_forbidden_mask(lane, legal_row, history):
    """For a parity==1 (White-to-move) row in Omok/Renju, build the colour-swapped board
    (original White -> Black=1, original Black -> White=2) and return boolean mask of moves
    in legal_row that remain legal for Black (not forbidden)."""
    if lane not in ("gomoku15_omok", "gomoku15_renju") or (len(history) % 2) == 0:
        return np.ones(len(legal_row), dtype=bool), 0
    board = [0] * 225
    # Original history: even ply = Black, odd ply = White.
    # Colour-swapped twin: original White (odd ply) becomes Black (1); original Black (even ply) becomes White (2).
    for ply, mv in enumerate(history):
        if 0 <= mv < 225:
            board[mv] = 1 if (ply % 2 == 1) else 2
    keep = np.ones(len(legal_row), dtype=bool)
    n_forb = 0
    for idx, mv in enumerate(legal_row):
        if mv >= 0 and is_black_forbidden(board, int(mv), lane):
            keep[idx] = False
            n_forb += 1
    return keep, n_forb


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    out_lanes = {}
    for lane in E.REPAIR8_164:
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
        # Round-trip check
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
        # Forbidden-move symmetry breaking audit for Omok/Renju on White-to-move rows
        forb_rows = 0
        forb_moves_total = 0
        forb_mass_total = 0.0
        white_rows = int((par_tr == 1).sum())
        if lane in ("gomoku15_omok", "gomoku15_renju"):
            for i in range(len(tr_meta)):
                if par_tr[i] == 1:
                    keep, nf = swapped_forbidden_mask(
                        lane, tr["legal"][i], tr_meta[i]["history"]
                    )
                    if nf > 0:
                        forb_rows += 1
                        forb_moves_total += nf
                        ok_i = tr["legal"][i] >= 0
                        forb_mass_total += float(tr["P"][i][ok_i & (~keep)].sum())
        # Calibration centered V vs qstar correlation
        v_cal = cal["V"][:128].astype(np.float64).copy()
        qs_cal = np.array([r["proxy"]["qstar"] for r in ref_cal], dtype=np.float64)
        for p in (0, 1):
            m = par_cal[:128] == p
            v_cal[m] -= v_cal[m].mean()
            qs_cal[m] -= qs_cal[m].mean()
        corr = (
            float(np.corrcoef(v_cal, qs_cal)[0, 1])
            if v_cal.std() > 1e-12 and qs_cal.std() > 1e-12
            else 0.0
        )
        out_lanes[lane] = dict(
            board_n=BOARD_N[lane],
            symmetry_group="D4_explicit_Z2_broken"
            if lane in ("gomoku15_omok", "gomoku15_renju")
            else "D4_x_Z2_exact",
            train_max_int_err=err_tr,
            cal_max_int_err=err_cal,
            roundtrip_max_err=rt_err,
            cal_vc_std=float(v_cal.std()),
            cal_vc_qstar_corr=corr,
            white_train_rows=white_rows,
            twin_forbidden_rows=forb_rows,
            twin_forbidden_row_share=float(forb_rows / max(1, white_rows)),
            twin_forbidden_moves_total=forb_moves_total,
            twin_forbidden_mean_policy_mass=float(forb_mass_total / max(1, white_rows)),
        )
        print(
            f"SYM164 {lane:16s} err={err_tr:.2e} rt={rt_err:.2e} corr={corr:.3f} "
            f"forb_rows={forb_rows}/{white_rows} forb_mass={out_lanes[lane]['twin_forbidden_mean_policy_mass']:.5f}",
            flush=True,
        )
    res = dict(
        schema="origin164_symmetry_check/v1",
        lanes=out_lanes,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe164" / "SYMMETRY_CHECK164.json", res)
    print("SYMMETRY_CHECK164_OK", len(out_lanes), flush=True)


if __name__ == "__main__":
    main()
