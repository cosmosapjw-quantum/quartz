#!/usr/bin/env python3
"""Origin165 C04: 100% Teacher-Free (Ab-Initio, I9-Guarded) Small Neural Network Self-Play & Policy Iteration.

Trains compact w8 and w16 QZ139MLP models strictly from scratch (Gen 0 -> Gen 1 -> Gen 2 -> Gen 3)
across all 8 ABINITIO8_165 lanes spanning all 6 game families (tictactoe, gravity_connect4, hex5,
chess, gomoku7, gomoku15_omok, go9_jp, go9_cn).

Uses diverse-root terminal self-play (128-192 distinct roots from pure train histories + 48 disjoint
cal_es validation roots), TD(gamma=0.95) Bayes-shrunk terminal outcomes, exact empirical MCTS visit
probabilities, Stiefel antipodal frames, M=8 GPU seeds with SAM (rho=0.05) + WD=5e-3 + every-epoch
early stopping + Polyak EMA consolidation.

Cryptographic Zero-Teacher Provenance Invariant (I9):
  - ZERO access to any width-32 checkpoint.
  - ZERO access to any precomputed policy/value .npz file.
  - w8 searches strictly with w8; w16 searches strictly with w16.
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import multiprocessing
import struct
import time
from pathlib import Path

import numpy as np

import engine165 as E

WIDTHS = (8, 16)
GENERATIONS = (1, 2, 3)
ALPHA_TERM = {1: 0.75, 2: 0.50, 3: 0.35}
GAMMA_TD = 0.95
SEEDS = (165401, 165403, 165407, 165409, 165413, 165427, 165431, 165437)
EPOCHS = 90
BATCH = 256
LR = 1.5e-3
WD = 5e-3
SAM_RHO = 0.05
EMA_DECAY = 0.95
BETA_EVB = 0.35
LAMBDA_SIDE = 1.5
LAMBDA_PASS = 0.5
DELTA_PASS = 1.5
TAU_PASS = 0.20
ES_EVERY = 1
NEG = -1e9
NAMES = ("w1", "b1", "wp", "bp", "wv", "bv")

LANE_SPEC = {
    "tictactoe": dict(
        sym="d4_4",
        size=3,
        n_reg=512,
        n_sp=96,
        sp_train=192,
        sp_val=48,
        max_steps=12,
        ply_cap=12,
        ply_end=999,
        has_pass=False,
        komi_off=0.0,
    ),
    "gravity_connect4": dict(
        sym="mir7",
        size=7,
        n_reg=512,
        n_sp=96,
        sp_train=192,
        sp_val=48,
        max_steps=42,
        ply_cap=45,
        ply_end=999,
        has_pass=False,
        komi_off=0.0,
    ),
    "hex5": dict(
        sym="rot2",
        size=5,
        n_reg=512,
        n_sp=96,
        sp_train=192,
        sp_val=48,
        max_steps=28,
        ply_cap=30,
        ply_end=999,
        has_pass=False,
        komi_off=0.0,
    ),
    "chess": dict(
        sym="none",
        size=8,
        n_reg=256,
        n_sp=48,
        sp_train=128,
        sp_val=48,
        max_steps=48,
        ply_cap=140,
        ply_end=999,
        has_pass=False,
        komi_off=0.0,
    ),
    "gomoku7": dict(
        sym="d4_4",
        size=7,
        n_reg=512,
        n_sp=96,
        sp_train=192,
        sp_val=48,
        max_steps=48,
        ply_cap=52,
        ply_end=999,
        has_pass=False,
        komi_off=0.0,
    ),
    "gomoku15_omok": dict(
        sym="d4_4",
        size=15,
        n_reg=256,
        n_sp=48,
        sp_train=128,
        sp_val=48,
        max_steps=48,
        ply_cap=120,
        ply_end=999,
        has_pass=False,
        komi_off=0.0,
    ),
    "go9_jp": dict(
        sym="d4_4",
        size=9,
        n_reg=256,
        n_sp=48,
        sp_train=128,
        sp_val=48,
        max_steps=48,
        ply_cap=120,
        ply_end=55,
        has_pass=True,
        komi_off=0.02,
    ),
    "go9_cn": dict(
        sym="d4_4",
        size=9,
        n_reg=256,
        n_sp=48,
        sp_train=128,
        sp_val=48,
        max_steps=48,
        ply_cap=120,
        ply_end=55,
        has_pass=True,
        komi_off=0.02,
    ),
}
D4_4_ELEMS = (0, 1, 4, 7)


def sym_elems(sym_kind):
    if sym_kind == "d4_4":
        return D4_4_ELEMS
    if sym_kind in ("mir7", "rot2"):
        return (0, 1)
    return (0,)


def sym_move(m, sym_kind, size, g):
    m = int(m)
    if g == 0 or m < 0:
        return m
    if sym_kind == "d4_4":
        if m == size * size:
            return m
        r, c = divmod(m, size)
        if g & 4:
            r, c = c, r
        if g & 2:
            r = size - 1 - r
        if g & 1:
            c = size - 1 - c
        return r * size + c
    if sym_kind == "mir7":
        return (size - 1) - m
    if sym_kind == "rot2":
        r, c = divmod(m, size)
        return (size - 1 - r) * size + (size - 1 - c)
    return m


def pure_histories(lane, split):
    """Read ONLY integer move histories (zero policy/value arrays)."""
    if split == "train":
        rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "train.rows.json.gz", "rt")
        )[:1536]
        return [(r["id"], list(r["history"])) for r in rows]
    if split == "cal_es":
        rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt")
        )[128:256]
        return [(r["id"], list(r["history"])) for r in rows]
    if split == "play":
        rows = json.loads((E.OUT159 / "data" / lane / "play.json").read_text())[:16]
        return [(i, list(r["history"])) for i, r in enumerate(rows)]
    raise ValueError(split)


def visits_to_target(vs):
    """Exact empirical MCTS visit distribution."""
    arr = np.array(vs, dtype=np.float64)
    tot = arr.sum()
    if tot <= 0.0:
        return np.full(len(arr), 1.0 / max(1, len(arr)), dtype=np.float32)
    return (arr / tot).astype(np.float32)


def write_qz139_np(path, width, actions, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    for k in NAMES:
        assert np.isfinite(arrays[k]).all(), (path, k)
    raw = (
        b"QZ139MLP"
        + struct.pack("<III", 256, width, actions)
        + b"".join(
            np.ascontiguousarray(arrays[k].astype("<f4")).tobytes() for k in NAMES
        )
    )
    path.write_bytes(raw)
    return E.model_identity(path)


def read_qz139_np(path):
    raw = Path(path).read_bytes()
    d_in, hid, n_act = struct.unpack_from("<III", raw, 8)
    off = 20

    def rd(n):
        nonlocal off
        a = np.frombuffer(raw, dtype=np.float32, count=n, offset=off).copy()
        off += 4 * n
        return a

    return dict(
        width=hid,
        actions=n_act,
        w1=rd(hid * d_in).reshape(hid, d_in),
        b1=rd(hid),
        wp=rd(n_act * hid).reshape(n_act, hid),
        bp=rd(n_act),
        wv=rd(hid),
        bv=rd(1),
    )


def antipodal_w1(width, rng):
    half = width // 2
    a = rng.standard_normal((256, half))
    q, _ = np.linalg.qr(a)
    u = q.T
    return (np.concatenate([u, -u], axis=0) * math.sqrt(2.0)).astype(np.float32)


def cmd_init_gen0():
    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    log_dir = E.RUN / "abinitio165" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / "init_gen0.jsonl")
    n_actions = {}
    try:
        for lane in E.ABINITIO8_165:
            st = nat.open(lane, [], features=False)
            n_actions[lane] = int(st["n_actions"])
            nat.forget()
    finally:
        nat.close()

    meta = dict(
        schema="origin165_abinitio_gen0/v1",
        n_actions=n_actions,
        models={},
        producer_sha256=E.sha(__file__),
    )
    for width in WIDTHS:
        meta["models"][f"w{width}"] = {}
        for lane in E.ABINITIO8_165:
            rng = np.random.default_rng(
                int(E.seed("abinitio165_gen0", lane, width)) & 0xFFFFFFFF
            )
            a = n_actions[lane]
            arrays = dict(
                w1=antipodal_w1(width, rng),
                b1=np.zeros((width,), dtype=np.float32),
                wp=np.zeros((a, width), dtype=np.float32),
                bp=np.zeros((a,), dtype=np.float32),
                wv=np.zeros((width,), dtype=np.float32),
                bv=np.zeros((1,), dtype=np.float32),
            )
            dst = E.abinitio_model(lane, width, 0)
            ident = write_qz139_np(dst, width, a, arrays)
            meta["models"][f"w{width}"][lane] = dict(
                path=str(dst), sha256=ident["sha256"], bytes=ident["bytes"], actions=a
            )
    E.write(E.RUN / "abinitio165" / "GEN0_META165.json", meta)
    print("ABINITIO_GEN0_DONE", len(n_actions), "lanes x 2 widths")


def _cache_sym_worker(task):
    lane, split, cid, items = task
    spec = LANE_SPEC[lane]
    sym_kind, size = spec["sym"], spec["size"]
    elems = sym_elems(sym_kind)
    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    log_dir = E.RUN / "abinitio165" / "cache_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / f"{lane}_{split}_{cid}.jsonl")
    xs = np.zeros((len(elems), len(items), 256), dtype=np.float32)
    leg_viol = 0
    try:
        for i, (_, hist) in enumerate(items):
            st0 = nat.open(lane, hist, features=True)
            xs[0, i] = st0["x256"]
            leg0 = {e["move_id"] for e in st0["legal"]}
            nat.forget()
            for gi, g in enumerate(elems[1:], start=1):
                hg = [sym_move(m, sym_kind, size, g) for m in hist]
                stg = nat.open(lane, hg, features=True)
                xs[gi, i] = stg["x256"]
                legg = {e["move_id"] for e in stg["legal"]}
                if legg != {sym_move(m, sym_kind, size, g) for m in leg0}:
                    leg_viol += 1
                nat.forget()
    finally:
        nat.close()
    return cid, xs, leg_viol


def cmd_cache_features(workers):
    out_dir = E.RUN / "abinitio165" / "feat_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    def run():
        summary = {}
        ctx = multiprocessing.get_context("spawn")
        for lane in E.ABINITIO8_165:
            summary[lane] = {}
            for split in ("train", "cal_es"):
                items = pure_histories(lane, split)
                n_chunks = min(workers, 16) if split == "train" else min(workers, 4)
                cs = math.ceil(len(items) / n_chunks)
                tasks = [
                    (lane, split, cid, items[cid * cs : (cid + 1) * cs])
                    for cid in range(n_chunks)
                    if items[cid * cs : (cid + 1) * cs]
                ]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers, mp_context=ctx
                ) as pool:
                    parts = list(pool.map(_cache_sym_worker, tasks))
                parts.sort(key=lambda t: t[0])
                x_sym = np.concatenate([p[1] for p in parts], axis=1)
                viol = sum(p[2] for p in parts)
                assert viol == 0, (lane, split, viol)
                npz_path = out_dir / f"{lane}_{split}.npz"
                tmp = out_dir / f"pending_{lane}_{split}.npz"
                np.savez_compressed(tmp, x_sym=x_sym)
                tmp.rename(npz_path)
                summary[lane][split] = dict(
                    rows=len(items), sym_k=int(x_sym.shape[0]), violations=viol
                )
            print(
                f"ABINITIO_CACHE {lane}: train={summary[lane]['train']['rows']}x{summary[lane]['train']['sym_k']} viol=0",
                flush=True,
            )
        return summary

    summary, cost = E.invocation_cost(run)
    E.write(
        out_dir / "CACHE_SUMMARY165.json",
        dict(schema="origin165_abinitio_cache/v1", lanes=summary, cost=cost),
    )
    E.write(
        E.RUN / "cost165" / f"abinitio_cache-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="abinitio_cache",
            workers=workers,
            cost=cost,
        ),
    )
    print("ABINITIO_CACHE_DONE", json.dumps(cost), flush=True)


def _selfplay_worker(task):
    lane, width, gen, split_tag, cid, jobs, model_path = task
    spec = LANE_SPEC[lane]
    n_sp = spec["n_sp"]
    ply_cap = spec["ply_cap"]
    max_steps = spec["max_steps"]
    alpha = ALPHA_TERM[gen]
    is_val = split_tag == "val"

    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    log_dir = E.RUN / "abinitio165" / f"w{width}" / f"gen{gen}" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / f"sp_{split_tag}_{lane}_{cid}.jsonl")

    xs, legs, pols, vals, plys = [], [], [], [], []
    term_games = 0
    total_games = 0
    try:
        for game_id, base_hist in jobs:
            total_games += 1
            rng = np.random.default_rng(
                int(E.seed("abinitio165_sp2", lane, width, gen, split_tag, game_id))
                & 0xFFFFFFFF
            )
            hist = list(base_hist)
            st = nat.open(lane, hist, features=True)
            traj = []
            step_k = 0
            while len(hist) < ply_cap and step_k < max_steps and not st["terminal"]:
                x256 = np.array(st["x256"], dtype=np.float32)
                cur_p = int(st["current_player"])
                r = nat.fixed(
                    model_path,
                    n_sp,
                    E.seed(
                        "abinitio165_sp2_mv",
                        lane,
                        width,
                        gen,
                        split_tag,
                        game_id,
                        len(hist),
                    ),
                    scores=True,
                )
                sc = r["root_action_scores"]
                mids = [int(s["move_id"]) for s in sc]
                pidxs = [int(s["policy_idx"]) for s in sc]
                vs = [int(s["visits"]) for s in sc]
                probs = visits_to_target(vs)
                traj.append(
                    (x256, pidxs, probs, float(r["root_value"]), cur_p, len(hist))
                )
                if step_k < 4:
                    p64 = probs.astype(np.float64)
                    p64 /= p64.sum()
                    chosen_idx = int(rng.choice(len(mids), p=p64))
                else:
                    p_sharp = np.power(np.maximum(probs.astype(np.float64), 1e-12), 4.0)
                    p_sharp /= p_sharp.sum()
                    chosen_idx = int(rng.choice(len(mids), p=p_sharp))
                st = nat.step(mids[chosen_idx], features=True)
                hist = list(st["history"])
                step_k += 1
            nat.forget()
            ob = st.get("outcome_black")
            has_term = bool(st["terminal"] and ob is not None)
            if has_term:
                term_games += 1
                ob_f = float(ob)
            else:
                ob_f = 0.0
            L_traj = len(traj)
            for t_idx, (x256, pidxs, probs, v_mcts, cur_p, pl) in enumerate(traj):
                if has_term:
                    disc = GAMMA_TD ** (L_traj - 1 - t_idx)
                    z_disc = (cur_p * ob_f) * disc
                    v_tgt = float(
                        np.clip((1.0 - alpha) * v_mcts + alpha * z_disc, -1.0, 1.0)
                    )
                    v_eval = float(z_disc)
                else:
                    v_tgt = float(np.clip(v_mcts, -1.0, 1.0))
                    v_eval = v_tgt
                if is_val:
                    # Include terminal-grounded positions for sharp sp_val MSE (or fallback if none)
                    if has_term or len(vals) < 32:
                        xs.append(x256)
                        legs.append(pidxs)
                        pols.append(probs)
                        vals.append(v_eval)
                        plys.append(pl)
                else:
                    xs.append(x256)
                    legs.append(pidxs)
                    pols.append(probs)
                    vals.append(v_tgt)
                    plys.append(pl)
    finally:
        nat.close()
    return cid, xs, legs, pols, vals, plys, term_games, total_games


def _selfregen_worker(task):
    lane, width, gen, tag, cid, items, model_path = task
    n_reg = LANE_SPEC[lane]["n_reg"]
    E.protocol_log("lifetime")
    b165_sha = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(
        E.BINARY165, b165_sha, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    log_dir = E.RUN / "abinitio165" / f"w{width}" / f"gen{gen}" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(log_dir / f"reg_{lane}_{tag}_{cid}.jsonl")
    pidx_list, pol_list = [], []
    vals = np.zeros(len(items), dtype=np.float32)
    top_v = np.zeros(len(items), dtype=np.int32)
    try:
        for i, (rid, hist) in enumerate(items):
            nat.open(lane, hist, features=False)
            r = nat.fixed(
                model_path,
                n_reg,
                E.seed("abinitio165_reg", lane, width, gen, tag, rid),
                scores=True,
            )
            sc = r["root_action_scores"]
            pidxs = [int(s["policy_idx"]) for s in sc]
            vs = [int(s["visits"]) for s in sc]
            pidx_list.append(pidxs)
            pol_list.append(visits_to_target(vs))
            vals[i] = float(r["root_value"])
            top_v[i] = max(vs) if vs else 0
            nat.forget()
    finally:
        nat.close()
    return cid, pidx_list, pol_list, vals, top_v


def pack_sparse(xs, leg_list, pol_list, vals, plys):
    n = len(leg_list)
    max_l = max(len(m) for m in leg_list)
    legal = np.full((n, max_l), -1, dtype=np.int32)
    policy = np.zeros((n, max_l), dtype=np.float32)
    for i, (pidxs, probs) in enumerate(zip(leg_list, pol_list)):
        k = len(pidxs)
        legal[i, :k] = pidxs
        policy[i, :k] = probs
    return dict(
        x=np.stack(xs, axis=0).astype(np.float32)
        if isinstance(xs, list)
        else xs.astype(np.float32),
        legal=legal,
        policy=policy,
        value=np.array(vals, dtype=np.float32),
        plys=np.array(plys, dtype=np.int32),
    )


def cmd_generate(width, gen, workers):
    out_root = E.RUN / "abinitio165" / f"w{width}" / f"gen{gen}" / "data"
    out_root.mkdir(parents=True, exist_ok=True)

    def run():
        recs = {}
        ctx = multiprocessing.get_context("spawn")
        for lane in E.ABINITIO8_165:
            prev_model = str(E.abinitio_model(lane, width, gen - 1))
            ident = E.model_identity(prev_model)
            assert ident["hidden"] == width
            spec = LANE_SPEC[lane]

            # Diverse training roots: play.json[:16] + evenly spaced distinct train.rows.json.gz[:1536]
            play_ops = [h for _, h in pure_histories(lane, "play")]
            tr_items = pure_histories(lane, "train")
            need_extra = spec["sp_train"] - len(play_ops)
            step = max(1, len(tr_items) // max(1, need_extra))
            offset = (
                (gen - 1) * 3
            )  # slightly shift sampled roots across generations for even broader coverage
            extra_ops = [
                tr_items[(offset + k * step) % len(tr_items)][1]
                for k in range(need_extra)
            ]
            tr_jobs = list(enumerate(play_ops + extra_ops))

            # Disjoint validation roots: calibration.rows.json.gz[128:128+sp_val]
            cal_items = pure_histories(lane, "cal_es")
            va_jobs = [(i, cal_items[i][1]) for i in range(spec["sp_val"])]

            sp_stats = {}
            for split_tag, jobs, fname in (
                ("train", tr_jobs, "selfplay_train.npz"),
                ("val", va_jobs, "selfplay_val.npz"),
            ):
                nc = min(workers, len(jobs))
                cs = math.ceil(len(jobs) / nc)
                tasks = [
                    (
                        lane,
                        width,
                        gen,
                        split_tag,
                        cid,
                        jobs[cid * cs : (cid + 1) * cs],
                        prev_model,
                    )
                    for cid in range(nc)
                    if jobs[cid * cs : (cid + 1) * cs]
                ]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers, mp_context=ctx
                ) as pool:
                    parts = list(pool.map(_selfplay_worker, tasks))
                parts.sort(key=lambda t: t[0])
                xs = [x for p in parts for x in p[1]]
                legs = [m for p in parts for m in p[2]]
                pols = [pr for p in parts for pr in p[3]]
                vals = [v for p in parts for v in p[4]]
                plys = [pl for p in parts for pl in p[5]]
                tg = sum(p[6] for p in parts)
                totg = sum(p[7] for p in parts)
                packed = pack_sparse(xs, legs, pols, vals, plys)
                tmp = out_root / f"pending_{lane}_{fname}"
                np.savez_compressed(tmp, **packed)
                tmp.rename(out_root / f"{lane}_{fname}")
                sp_stats[split_tag] = dict(
                    games=totg,
                    terminal_games=tg,
                    positions=len(xs),
                    val_std=float(np.std(vals)) if vals else 0.0,
                )

            reg_info = {}
            for tag in ("train", "cal_es"):
                items = pure_histories(lane, tag)
                nc = min(workers, 16) if tag == "train" else min(workers, 4)
                c_sz = math.ceil(len(items) / nc)
                r_tasks = [
                    (
                        lane,
                        width,
                        gen,
                        tag,
                        cid,
                        items[cid * c_sz : (cid + 1) * c_sz],
                        prev_model,
                    )
                    for cid in range(nc)
                    if items[cid * c_sz : (cid + 1) * c_sz]
                ]
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers, mp_context=ctx
                ) as pool:
                    r_parts = list(pool.map(_selfregen_worker, r_tasks))
                r_parts.sort(key=lambda t: t[0])
                r_leg = [m for p in r_parts for m in p[1]]
                r_pol = [pr for p in r_parts for pr in p[2]]
                r_val = np.concatenate([p[3] for p in r_parts])
                r_top = np.concatenate([p[4] for p in r_parts])
                r_ply = [len(h) for _, h in items]
                x_base = np.load(
                    E.RUN / "abinitio165" / "feat_cache" / f"{lane}_{tag}.npz"
                )["x_sym"][0]
                packed = pack_sparse(x_base, r_leg, r_pol, r_val, r_ply)
                tmp = out_root / f"pending_{lane}_{tag}.npz"
                np.savez_compressed(tmp, **packed)
                tmp.rename(out_root / f"{lane}_{tag}.npz")
                reg_info[tag] = dict(
                    rows=len(items),
                    fanout=float((r_top <= 1).mean()),
                    med_top=float(np.median(r_top)),
                    val_std=float(np.std(r_val)),
                )

            recs[lane] = dict(
                prev_model_sha256=ident["sha256"],
                prev_model_width=ident["hidden"],
                selfplay=sp_stats,
                regen=reg_info,
            )
            st_tr, st_va = sp_stats["train"], sp_stats["val"]
            print(
                f"ABINITIO_GEN w{width} G{gen} {lane:16s}: sp_tr={st_tr['terminal_games']}/{st_tr['games']}({st_tr['positions']}p) "
                f"sp_va={st_va['terminal_games']}/{st_va['games']}({st_va['positions']}p,std={st_va['val_std']:.2f}) "
                f"reg_top={reg_info['train']['med_top']:.0f}",
                flush=True,
            )
        return recs

    recs, cost = E.invocation_cost(run)
    E.write(
        out_root / "GEN_DATA_SUMMARY165.json",
        dict(
            schema="origin165_abinitio_gen_data/v1",
            width=width,
            gen=gen,
            lanes=recs,
            cost=cost,
        ),
    )
    E.write(
        E.RUN
        / "cost165"
        / f"abinitio_gen_w{width}_g{gen}-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command=f"abinitio_gen_w{width}_g{gen}",
            workers=workers,
            cost=cost,
        ),
    )
    print(f"ABINITIO_GEN_DONE w{width} G{gen}", json.dumps(cost), flush=True)


def compute_policy_weights(x, legal, P, prev_params):
    x64 = x.astype(np.float64)
    z = np.maximum(
        0.0,
        x64 @ prev_params["w1"].astype(np.float64).T
        + prev_params["b1"].astype(np.float64),
    )
    logits = z @ prev_params["wp"].astype(np.float64).T + prev_params["bp"].astype(
        np.float64
    )
    ok = legal >= 0
    g = np.where(ok, np.take_along_axis(logits, np.where(ok, legal, 0), 1), -1e30)
    g -= g.max(1, keepdims=True)
    ep = np.where(ok, np.exp(g), 0.0)
    prior = ep / np.maximum(ep.sum(1, keepdims=True), 1e-12)
    P64 = P.astype(np.float64)
    kl = np.where(
        P64 > 1e-12,
        P64 * (np.log(np.maximum(P64, 1e-12)) - np.log(np.maximum(prior, 1e-12))),
        0.0,
    ).sum(1)
    n_leg = ok.sum(1).astype(np.float64)
    conc = np.clip(P64.max(1) * n_leg / 4.0, 0.5, 2.5)
    evb = np.clip(1.0 + BETA_EVB * kl, 0.5, 2.5)
    return (evb * conc).astype(np.float32)


def pad_cols(a, width, fill):
    if a.shape[1] >= width:
        return a
    return np.concatenate(
        [a, np.full((a.shape[0], width - a.shape[1]), fill, dtype=a.dtype)], axis=1
    )


def filter_go_pass(lane, legal, P, plys):
    spec = LANE_SPEC[lane]
    n = legal.shape[0]
    is_mid = np.zeros(n, dtype=np.float32)
    if not spec["has_pass"]:
        return P, is_mid
    pass_id = spec["size"] * spec["size"]
    ply_end = spec["ply_end"]
    P_out = P.astype(np.float64).copy()
    ok = legal >= 0
    for i in range(n):
        idx = np.where(legal[i] == pass_id)[0]
        p_pass = float(P_out[i, idx[0]]) if len(idx) == 1 else 0.0
        if plys[i] < ply_end and p_pass < TAU_PASS:
            is_mid[i] = 1.0
            if len(idx) == 1 and p_pass > 0.0:
                P_out[i, idx[0]] = 0.0
                s = P_out[i, ok[i]].sum()
                if s > 1e-12:
                    P_out[i] /= s
    return P_out.astype(np.float32), is_mid


def assemble_training_split(lane, width, gen, prev_params):
    spec = LANE_SPEC[lane]
    sym_kind, size = spec["sym"], spec["size"]
    elems = sym_elems(sym_kind)

    d_cur = np.load(
        E.RUN / "abinitio165" / f"w{width}" / f"gen{gen}" / "data" / f"{lane}_train.npz"
    )
    x_sym = np.load(E.RUN / "abinitio165" / "feat_cache" / f"{lane}_train.npz")["x_sym"]
    P_reg, mid_reg = filter_go_pass(
        lane, d_cur["legal"], d_cur["policy"], d_cur["plys"]
    )
    Wp_reg = compute_policy_weights(d_cur["x"], d_cur["legal"], P_reg, prev_params)
    V_reg = d_cur["value"].astype(np.float32)
    if gen == 1:
        Wv_reg = np.where(np.abs(V_reg) >= 0.05, 1.0, 0.0).astype(np.float32)
    else:
        Wv_reg = np.ones_like(V_reg, dtype=np.float32)
    par_reg = (d_cur["plys"] % 2).astype(np.int64)

    xs, legals, Ps, Vs, Wps, Wvs, pars, mids = [], [], [], [], [], [], [], []
    for gi, g in enumerate(elems):
        xs.append(x_sym[gi])
        if g == 0:
            leg_g = d_cur["legal"].astype(np.int64)
        else:
            leg_g = np.vectorize(lambda m: sym_move(m, sym_kind, size, g))(
                d_cur["legal"]
            ).astype(np.int64)
        legals.append(leg_g)
        Ps.append(P_reg)
        Vs.append(V_reg)
        Wps.append(Wp_reg)
        Wvs.append(Wv_reg)
        pars.append(par_reg)
        mids.append(mid_reg)

    # Sliding-window diverse self-play train trajectories
    for g_prev in range(max(1, gen - 1), gen + 1):
        sp_path = (
            E.RUN
            / "abinitio165"
            / f"w{width}"
            / f"gen{g_prev}"
            / "data"
            / f"{lane}_selfplay_train.npz"
        )
        if not sp_path.exists():
            continue
        sp = np.load(sp_path)
        if sp["x"].shape[0] == 0:
            continue
        P_sp, mid_sp = filter_go_pass(lane, sp["legal"], sp["policy"], sp["plys"])
        mult = 1.25 if g_prev == gen else 0.75
        Wp_sp = (
            compute_policy_weights(sp["x"], sp["legal"], P_sp, prev_params) * mult
        ).astype(np.float32)
        Wv_sp = np.full(sp["x"].shape[0], mult, dtype=np.float32)
        xs.append(sp["x"].astype(np.float32))
        legals.append(sp["legal"].astype(np.int64))
        Ps.append(P_sp)
        Vs.append(sp["value"].astype(np.float32))
        Wps.append(Wp_sp)
        Wvs.append(Wv_sp)
        pars.append((sp["plys"] % 2).astype(np.int64))
        mids.append(mid_sp)

    max_l = max(l.shape[1] for l in legals)
    tr_ds = dict(
        x=np.concatenate(xs, axis=0),
        legal=np.concatenate([pad_cols(l, max_l, -1) for l in legals], axis=0),
        P=np.concatenate([pad_cols(p, max_l, 0.0) for p in Ps], axis=0),
        V=np.concatenate(Vs, axis=0),
        Wp=np.concatenate(Wps, axis=0),
        Wv=np.concatenate(Wvs, axis=0),
        parity=np.concatenate(pars, axis=0),
        midgame=np.concatenate(mids, axis=0),
    )

    d_es = np.load(
        E.RUN
        / "abinitio165"
        / f"w{width}"
        / f"gen{gen}"
        / "data"
        / f"{lane}_cal_es.npz"
    )
    P_es, mid_es = filter_go_pass(lane, d_es["legal"], d_es["policy"], d_es["plys"])
    es_pol = dict(
        x=d_es["x"].astype(np.float32),
        legal=d_es["legal"].astype(np.int64),
        P=P_es,
        V=d_es["value"].astype(np.float32),
        parity=(d_es["plys"] % 2).astype(np.int64),
        midgame=mid_es,
    )
    d_spv = np.load(
        E.RUN
        / "abinitio165"
        / f"w{width}"
        / f"gen{gen}"
        / "data"
        / f"{lane}_selfplay_val.npz"
    )
    sp_val = dict(
        x=d_spv["x"].astype(np.float32),
        legal=d_spv["legal"].astype(np.int64),
        P=d_spv["policy"].astype(np.float32),
        V=d_spv["value"].astype(np.float32),
        parity=(d_spv["plys"] % 2).astype(np.int64),
        midgame=np.zeros(d_spv["x"].shape[0], dtype=np.float32),
    )
    return tr_ds, es_pol, sp_val


def train_abinitio_lane_gpu(
    lane, width, gen, tr_ds, es_pol, sp_val, prev_params, device
):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = LANE_SPEC[lane]
    actions = int(prev_params["actions"])
    pass_id = actions - 1 if spec["has_pass"] else -1
    komi_off = float(spec["komi_off"])
    m = len(SEEDS)

    stacked = {k: [] for k in NAMES}
    for idx, sd in enumerate(SEEDS):
        rng = np.random.default_rng(
            int(E.seed("abinitio165_init2", lane, width, gen, sd)) & 0xFFFFFFFF
        )
        if gen >= 2 and idx >= m // 2:
            noise = 0.0 if idx == m - 1 else 0.01
            stacked["w1"].append(
                torch.tensor(
                    prev_params["w1"] + rng.normal(0, noise, prev_params["w1"].shape),
                    dtype=torch.float32,
                )
            )
            stacked["b1"].append(torch.tensor(prev_params["b1"], dtype=torch.float32))
            stacked["wp"].append(
                torch.tensor(
                    prev_params["wp"] + rng.normal(0, noise, prev_params["wp"].shape),
                    dtype=torch.float32,
                )
            )
            stacked["bp"].append(torch.tensor(prev_params["bp"], dtype=torch.float32))
            stacked["wv"].append(
                torch.tensor(
                    prev_params["wv"] + rng.normal(0, noise, prev_params["wv"].shape),
                    dtype=torch.float32,
                )
            )
            stacked["bv"].append(
                torch.tensor(prev_params["bv"][0], dtype=torch.float32)
            )
        else:
            w1 = antipodal_w1(width, rng)
            bound_h = 0.25 / math.sqrt(width)
            stacked["w1"].append(torch.tensor(w1, dtype=torch.float32))
            stacked["b1"].append(torch.zeros((width,), dtype=torch.float32))
            stacked["wp"].append(
                torch.tensor(
                    rng.uniform(-bound_h, bound_h, (actions, width)),
                    dtype=torch.float32,
                )
            )
            stacked["bp"].append(torch.zeros((actions,), dtype=torch.float32))
            stacked["wv"].append(
                torch.tensor(
                    rng.uniform(-bound_h, bound_h, (width,)), dtype=torch.float32
                )
            )
            stacked["bv"].append(torch.tensor(0.0, dtype=torch.float32))

    params = {
        k: torch.stack(v).to(device=device, dtype=torch.float32).requires_grad_(True)
        for k, v in stacked.items()
    }
    ema_params = {k: v.detach().clone() for k, v in params.items()}

    def to_sp(ds, has_w=False):
        legal = torch.tensor(ds["legal"], device=device, dtype=torch.long)
        ok = legal >= 0
        out = dict(
            n=legal.shape[0],
            x=torch.tensor(ds["x"], device=device, dtype=torch.float32),
            legal_s=torch.where(ok, legal, torch.zeros_like(legal)),
            ok=ok,
            is_board=(ok & (legal != pass_id)) if pass_id >= 0 else ok,
            P=torch.tensor(ds["P"], device=device, dtype=torch.float32),
            V=torch.tensor(ds["V"], device=device, dtype=torch.float32),
            parity=torch.tensor(ds["parity"], device=device, dtype=torch.long),
            midgame=torch.tensor(ds["midgame"], device=device, dtype=torch.float32),
        )
        if has_w:
            out["Wp"] = torch.tensor(ds["Wp"], device=device, dtype=torch.float32)
            out["Wv"] = torch.tensor(ds["Wv"], device=device, dtype=torch.float32)
        return out

    tr = to_sp(tr_ds, has_w=True)
    epol = to_sp(es_pol)
    sval = to_sp(sp_val)

    def fwd(p, x):
        z = torch.relu(torch.einsum("mbd,mhd->mbh", x, p["w1"]) + p["b1"][:, None, :])
        logits = torch.einsum("mbh,mah->mba", z, p["wp"]) + p["bp"][:, None, :]
        val = torch.tanh(torch.einsum("mbh,mh->mb", z, p["wv"]) + p["bv"][:, None])
        return logits, val

    def batch_loss(p, idx):
        logits, val = fwd(p, tr["x"][idx])
        g = logits.gather(-1, tr["legal_s"][idx]).masked_fill(~tr["ok"][idx], NEG)
        lp = torch.log_softmax(g, -1)
        wp = tr["Wp"][idx]
        wv = tr["Wv"][idx]
        ce = -(wp * (tr["P"][idx] * lp).sum(-1)).sum(1) / wp.sum(1).clamp_min(1e-6)
        mse = (wv * ((val - tr["V"][idx]) ** 2)).sum(1) / wv.sum(1).clamp_min(1e-6)
        loss = ce + 1.0 * mse
        if pass_id >= 0:
            par = tr["parity"][idx]
            m0, m1 = (par == 0).float(), (par == 1).float()
            v0 = (val * m0).sum(1) / m0.sum(1).clamp_min(1.0)
            v1 = (val * m1).sum(1) / m1.sum(1).clamp_min(1.0)
            l_pass = logits[:, :, pass_id]
            max_b = (
                logits.gather(-1, tr["legal_s"][idx])
                .masked_fill(~tr["is_board"][idx], NEG)
                .max(-1)
                .values
            )
            loss = (
                loss
                + LAMBDA_SIDE * ((v0 + komi_off) ** 2 + (v1 - komi_off) ** 2)
                + LAMBDA_PASS
                * (
                    tr["midgame"][idx] * torch.relu(l_pass - max_b + DELTA_PASS) ** 2
                ).mean(1)
            )
        return loss

    def eval_pair(p):
        with torch.no_grad():
            logits, _ = fwd(p, epol["x"].expand(m, -1, -1))
            g = logits.gather(-1, epol["legal_s"].expand(m, -1, -1)).masked_fill(
                ~epol["ok"][None], NEG
            )
            lp = torch.log_softmax(g, -1)
            ce = -(epol["P"][None] * lp).sum(-1).mean(1)
            z_sp = torch.relu(
                torch.einsum("mbd,mhd->mbh", sval["x"].expand(m, -1, -1), p["w1"])
                + p["b1"][:, None, :]
            )
            v_sp = torch.tanh(
                torch.einsum("mbh,mh->mb", z_sp, p["wv"]) + p["bv"][:, None]
            )
            mse = ((v_sp - sval["V"][None]) ** 2).mean(1)
            loss = ce + 1.0 * mse
            if pass_id >= 0:
                l_pass = logits[:, :, pass_id]
                max_b = (
                    logits.gather(-1, epol["legal_s"].expand(m, -1, -1))
                    .masked_fill(~epol["is_board"][None], NEG)
                    .max(-1)
                    .values
                )
                loss = loss + LAMBDA_PASS * (
                    epol["midgame"][None] * torch.relu(l_pass - max_b + DELTA_PASS) ** 2
                ).mean(1)
            return dict(loss=loss.double(), ce=ce.double(), mse=mse.double())

    prev_t = {
        "w1": torch.tensor(prev_params["w1"], device=device)
        .unsqueeze(0)
        .expand(m, -1, -1),
        "b1": torch.tensor(prev_params["b1"], device=device).unsqueeze(0).expand(m, -1),
        "wp": torch.tensor(prev_params["wp"], device=device)
        .unsqueeze(0)
        .expand(m, -1, -1),
        "bp": torch.tensor(prev_params["bp"], device=device).unsqueeze(0).expand(m, -1),
        "wv": torch.tensor(prev_params["wv"], device=device).unsqueeze(0).expand(m, -1),
        "bv": torch.tensor(prev_params["bv"][0], device=device).unsqueeze(0).expand(m),
    }
    prev_ev = eval_pair(prev_t)
    prev_es_loss = float(prev_ev["loss"][0].item())
    prev_es_ce = float(prev_ev["ce"][0].item())
    prev_es_mse = float(prev_ev["mse"][0].item())

    opt = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=WD)
    n_tr = tr["n"]
    steps_per_ep = math.ceil(n_tr / BATCH)
    total_steps = EPOCHS * steps_per_ep
    gens = [
        torch.Generator().manual_seed(int(sd) * 7919 + width * 97 + gen * 13)
        for sd in SEEDS
    ]

    ev0, ev1 = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    torch.cuda.synchronize()
    cpu0 = time.process_time()
    ev0.record()
    best_es = None
    best_ema = None
    step = 0
    for ep in range(1, EPOCHS + 1):
        perms = torch.stack([torch.randperm(n_tr, generator=g) for g in gens]).to(
            device
        )
        for k in range(steps_per_ep):
            idx = perms[:, k * BATCH : (k + 1) * BATCH]
            lr_now = LR * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            batch_loss(params, idx).sum().backward()
            with torch.no_grad():
                sq = torch.zeros(m, device=device, dtype=torch.float32)
                for p in params.values():
                    sq += p.grad.reshape(m, -1).pow(2).sum(1)
                gnorm = sq.sqrt().clamp_min(1e-12)
                eps = {}
                for nm, p in params.items():
                    e = p.grad * (SAM_RHO / gnorm).view((m,) + (1,) * (p.dim() - 1))
                    p.add_(e)
                    eps[nm] = e
            opt.zero_grad(set_to_none=True)
            batch_loss(params, idx).sum().backward()
            with torch.no_grad():
                for nm, p in params.items():
                    p.sub_(eps[nm])
            opt.step()
            with torch.no_grad():
                for nm, p in params.items():
                    ema_params[nm].mul_(EMA_DECAY).add_(p, alpha=1.0 - EMA_DECAY)
            step += 1

        if ep % ES_EVERY == 0:
            for tag_b, cur in (
                ("es", {k: v.detach() for k, v in params.items()}),
                ("ema", {k: v.detach() for k, v in ema_params.items()}),
            ):
                em = eval_pair(cur)
                holder = best_es if tag_b == "es" else best_ema
                if holder is None:
                    holder = dict(
                        loss=em["loss"].clone(),
                        epoch=torch.full((m,), ep, device=device, dtype=torch.long),
                        params={k: v.clone() for k, v in cur.items()},
                    )
                else:
                    better = em["loss"] < holder["loss"]
                    holder["loss"] = torch.where(better, em["loss"], holder["loss"])
                    holder["epoch"] = torch.where(
                        better, torch.full_like(holder["epoch"], ep), holder["epoch"]
                    )
                    for k, v in cur.items():
                        holder["params"][k] = torch.where(
                            better.view((m,) + (1,) * (v.dim() - 1)),
                            v,
                            holder["params"][k],
                        )
                if tag_b == "es":
                    best_es = holder
                else:
                    best_ema = holder

    ev1.record()
    torch.cuda.synchronize()
    gpu_s = ev0.elapsed_time(ev1) / 1000.0
    cpu_s = time.process_time() - cpu0

    em_es = eval_pair(best_es["params"])
    em_ema = eval_pair(best_ema["params"])
    best_cand = None
    for variant, holder, em in (("es", best_es, em_es), ("ema", best_ema, em_ema)):
        for i, sd in enumerate(SEEDS):
            lv = float(em["loss"][i].item())
            if best_cand is None or lv < best_cand["es_loss"]:
                best_cand = dict(
                    variant=variant,
                    seed=int(sd),
                    idx=i,
                    ep=int(holder["epoch"][i].item()),
                    pset=holder["params"],
                    es_loss=lv,
                    es_ce=float(em["ce"][i].item()),
                    es_mse=float(em["mse"][i].item()),
                )

    i = best_cand["idx"]
    pset = best_cand["pset"]
    arrays = dict(
        w1=pset["w1"][i].detach().cpu().numpy(),
        b1=pset["b1"][i].detach().cpu().numpy(),
        wp=pset["wp"][i].detach().cpu().numpy(),
        bp=pset["bp"][i].detach().cpu().numpy(),
        wv=pset["wv"][i].detach().cpu().numpy(),
        bv=pset["bv"][i].reshape(1).detach().cpu().numpy(),
    )
    dst = E.abinitio_model(lane, width, gen)
    ident = write_qz139_np(dst, width, actions, arrays)
    improved = best_cand["es_loss"] < prev_es_loss
    print(
        f"ABINITIO_TRAIN w{width} G{gen} {lane:16s}: {best_cand['variant']}_s{best_cand['seed']}(ep{best_cand['ep']:02d}) "
        f"loss={best_cand['es_loss']:.4f}(prev={prev_es_loss:.4f}) ce={best_cand['es_ce']:.3f}({prev_es_ce:.3f}) "
        f"mse={best_cand['es_mse']:.3f}({prev_es_mse:.3f}) imp={improved} gpu={gpu_s:.2f}s",
        flush=True,
    )
    return dict(
        lane=lane,
        width=width,
        gen=gen,
        train_rows=n_tr,
        winner=f"{best_cand['variant']}_s{best_cand['seed']}",
        best_epoch=best_cand["ep"],
        es_loss=best_cand["es_loss"],
        es_ce=best_cand["es_ce"],
        es_mse=best_cand["es_mse"],
        prev_es_loss=prev_es_loss,
        prev_es_ce=prev_es_ce,
        prev_es_mse=prev_es_mse,
        improved_over_prev=bool(improved),
        sha256=ident["sha256"],
        bytes=ident["bytes"],
        gpu_seconds=gpu_s,
        cpu_seconds=cpu_s,
    )


def cmd_train(width, gen):
    import torch

    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    t0 = time.perf_counter()
    summary = dict(
        schema="origin165_abinitio_train_gpu/v1",
        device=torch.cuda.get_device_name(0),
        width=width,
        gen=gen,
        lanes={},
        gpu_seconds_total=0.0,
        cpu_seconds_total=0.0,
        producer_sha256=E.sha(__file__),
    )
    for lane in E.ABINITIO8_165:
        prev_params = read_qz139_np(E.abinitio_model(lane, width, gen - 1))
        assert prev_params["width"] == width
        tr_ds, es_pol, sp_val = assemble_training_split(lane, width, gen, prev_params)
        r = train_abinitio_lane_gpu(
            lane, width, gen, tr_ds, es_pol, sp_val, prev_params, device
        )
        summary["lanes"][lane] = r
        summary["gpu_seconds_total"] += r["gpu_seconds"]
        summary["cpu_seconds_total"] += r["cpu_seconds"]
    summary["improved_count"] = sum(
        1 for r in summary["lanes"].values() if r["improved_over_prev"]
    )
    summary["wall_seconds"] = time.perf_counter() - t0
    E.write(
        E.RUN / "abinitio165" / f"w{width}" / f"gen{gen}" / "TRAIN_SUMMARY165.json",
        summary,
    )
    print(
        f"ABINITIO_TRAIN_DONE w{width} G{gen}: improved={summary['improved_count']}/8 "
        f"gpu={summary['gpu_seconds_total']:.2f}s wall={summary['wall_seconds']:.1f}s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("init_gen0", "cache_features", "generate", "train"))
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--gen", type=int, default=1)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.cmd == "init_gen0":
        cmd_init_gen0()
    elif a.cmd == "cache_features":
        cmd_cache_features(a.workers)
    elif a.cmd == "generate":
        cmd_generate(a.width, a.gen, a.workers)
    else:
        cmd_train(a.width, a.gen)


if __name__ == "__main__":
    main()
