#!/usr/bin/env python3
"""Origin166 C09 (Experiment F): 100% Teacher-Free (I9=0) Self-Play Co-Evolution Training Study
Evaluated at BOTH Equal Self-Play Position Count (P13) AND Equal Total Wall-Clock Time (P14),
Plus Strictly Segregated External-Engine Diagnostics (diagnostic_only=True).

Four 2x2 arms trained from identical random Gen0 initial seeds across 5 distinct game families
(othello6, gravity_connect4, hex5, gomoku7, go9_cn with STN midgame pass barrier):
  1. resnet_base   : ResNet-SE               + Fixed-V5eb         + StatObserver
  2. resnet_coevol : ResNet-SE               + EventDriven-2Step  + Co-updated Plastic-CTM
  3. qcn_base      : QCN-RT-Direct-SE (loc)  + Fixed-V5eb         + StatObserver
  4. qcn_coevol    : QCN-RT-Direct-SE (loc)  + EventDriven-2Step  + Co-updated Plastic-CTM
"""

import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
import resource
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
import qcn_rt166 as Q
import train_observers166 as OBS

ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
BIN = RUN / "native166" / "mcts_demo166"
GPY = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"
SRV = D / "gpu_server166.py"
EXT_RT = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime"
)
OUT = RUN / "exp_f_learning166"
CKPT = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

LANES5 = (
    ("othello6", "othello", 8),
    ("gravity_connect4", "connect4", 8),
    ("hex5", "hex", 8),
    ("gomoku7", "gomoku", 8),
    ("go9_cn", "go", 6),
)


def children_cpu():
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def save_ckpt(path, arch, se_mode, model):
    torch.save(
        dict(
            arch=arch,
            se_mode=se_mode,
            K=16,
            d=128,
            state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        ),
        path,
    )


def prepare_examples(raw_rows):
    ex = []
    for r in raw_rows:
        if not r["legal"]:
            continue
        g = Q.parse_item_to_graph(r)
        leg = g["legal"]
        L = len(leg)
        idx_map = {a: i for i, a in enumerate(leg)}
        pi = np.zeros(L, dtype=np.float32)
        for a, pr in r["visit_probs"]:
            if int(a) in idx_map:
                pi[idx_map[int(a)]] = float(pr)
        s = pi.sum()
        pi = pi / s if s > 0 else np.full(L, 1.0 / L, dtype=np.float32)
        qs = np.zeros(L, dtype=np.float32)
        qm = np.zeros(L, dtype=np.bool_)
        for a, qv in r["action_qs"]:
            if int(a) in idx_map:
                qs[idx_map[int(a)]] = float(qv)
                qm[idx_map[int(a)]] = True
        ex.append(
            dict(
                lane=r["lane"],
                graph=g,
                pi=pi,
                qs=qs,
                q_mask=qm,
                val=float(r["value_target"]),
                is_go_mid=(r["lane"] == "go9_cn" and r["ply"] < 50),
            )
        )
    return ex


def collate_sup(examples, dev):
    b = Q.collate_graphs([e["graph"] for e in examples], dev)
    B, max_L = b["M"].shape
    pi = torch.zeros(B, max_L, dtype=torch.float32)
    qs = torch.zeros(B, max_L, dtype=torch.float32)
    qm = torch.zeros(B, max_L, dtype=torch.bool)
    val = torch.tensor([e["val"] for e in examples], dtype=torch.float32)
    go_mid = torch.tensor([e["is_go_mid"] for e in examples], dtype=torch.bool)
    for i, e in enumerate(examples):
        l = len(e["pi"])
        pi[i, :l] = torch.from_numpy(e["pi"])
        qs[i, :l] = torch.from_numpy(e["qs"])
        qm[i, :l] = torch.from_numpy(e["q_mask"])
    b.update(
        pi=pi.to(dev),
        qs=qs.to(dev),
        qm=qm.to(dev),
        val=val.to(dev),
        go_mid=go_mid.to(dev),
    )
    return b


def gen_selfplay_gen(
    arm, gen_idx, ctrl, obs_kind, obs_path, ckpt_path, budget_us=10000
):
    gpu_cmd = f"{GPY} -B {SRV} {ckpt_path}"
    t0 = time.perf_counter()
    by_lane = {}

    def _one(item):
        lane, _, n_games = item
        seed = 1660900 + gen_idx * 1000 + sum(ord(c) for c in (arm + lane))
        p = subprocess.run(
            [
                str(BIN),
                "--coevol166",
                "selfplay_data",
                lane,
                str(n_games),
                str(seed),
                ctrl,
                obs_kind,
                obs_path,
                gpu_cmd,
                str(budget_us),
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
        return lane, rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for lane, rows in ex.map(_one, LANES5):
            by_lane[lane] = rows
    wall = time.perf_counter() - t0
    return by_lane, wall


def train_from_init(
    arch, se_mode, init_ckpt, train_by_lane, dev, epochs=18, seed=16609, max_wall_s=None
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Q.build_gpu_model(arch, se_mode=se_mode, K=16, d=128).to(dev)
    blob = torch.load(init_ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-3)
    rng = np.random.default_rng(seed)
    ex_by_lane = {ln: prepare_examples(rows) for ln, rows in train_by_lane.items()}
    bs = 48
    t0 = time.perf_counter()
    t_g0 = torch.cuda.Event(enable_timing=True)
    t_g1 = torch.cuda.Event(enable_timing=True)
    t_g0.record()
    epochs_done = 0
    for ep in range(epochs):
        if (
            max_wall_s is not None
            and (time.perf_counter() - t0) >= max_wall_s
            and ep >= 2
        ):
            break
        model.train()
        lanes = list(ex_by_lane.keys())
        rng.shuffle(lanes)
        for ln in lanes:
            arr = ex_by_lane[ln]
            if len(arr) < 2:
                continue
            idx = rng.permutation(len(arr))
            for i in range(0, len(arr), bs):
                sub = [arr[j] for j in idx[i : i + bs]]
                if len(sub) < 2:
                    continue
                batch = collate_sup(sub, dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                ):
                    out = model(batch)
                    log_p = F.log_softmax(out["logits"].float(), dim=-1)
                    pol_loss = (
                        -(batch["pi"] * log_p * batch["M"].float()).sum(dim=-1).mean()
                    )
                    val_loss = F.mse_loss(out["value"].float(), batch["val"])
                    q_loss = (
                        F.smooth_l1_loss(
                            out["q_pred"].float()[batch["qm"]],
                            batch["qs"][batch["qm"]],
                            beta=0.1,
                        )
                        if batch["qm"].any()
                        else torch.tensor(0.0, device=dev)
                    )
                    # STN Go midgame pass-stopping barrier
                    pass_mask = (
                        (batch["A_type"] == 7)
                        & batch["M"]
                        & batch["go_mid"].unsqueeze(1)
                    )
                    stn_loss = (
                        torch.softmax(out["logits"].float(), dim=-1)[pass_mask].mean()
                        if pass_mask.any()
                        else torch.tensor(0.0, device=dev)
                    )
                    loss = pol_loss + 1.5 * val_loss + 1.0 * q_loss + 0.5 * stn_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        epochs_done += 1
    t_g1.record()
    torch.cuda.synchronize(dev)
    gpu_s = float(t_g0.elapsed_time(t_g1) / 1000.0)
    wall_s = time.perf_counter() - t0
    model.eval()
    return model, gpu_s, wall_s, epochs_done


def arena_5fam(
    a_ctrl,
    a_obs_k,
    a_obs_p,
    a_ckpt,
    b_ctrl,
    b_obs_k,
    b_obs_p,
    b_ckpt,
    n_pairs=6,
    budget_us=8000,
    seed_base=166900,
):
    a_gpu = f"{GPY} -B {SRV} {a_ckpt}"
    b_gpu = f"{GPY} -B {SRV} {b_ckpt}"
    tasks = [(ln, i, seed_base + i * 37) for i, (ln, _, _) in enumerate(LANES5)]

    def _run(t):
        ln, _, sd = t
        p = subprocess.run(
            [
                str(BIN),
                "--coevol166",
                "arena",
                ln,
                str(n_pairs),
                str(sd),
                str(budget_us),
                a_ctrl,
                a_obs_k,
                a_obs_p,
                a_gpu,
                b_ctrl,
                b_obs_k,
                b_obs_p,
                b_gpu,
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        return ln, json.loads(p.stdout.strip().splitlines()[-1])

    per_lane = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for ln, res in ex.map(_run, tasks):
            per_lane[ln] = res
    macro = float(np.mean([per_lane[ln]["score_a"] for ln, _, _ in LANES5]))
    return dict(macro_score_a=macro, per_lane=per_lane)


def exact_regret_othello6(
    ckpt_path, ctrl="fixed_v5eb", obs_k="stat", obs_p="none", n_pos=40, budget_us=8000
):
    gpu_cmd = f"{GPY} -B {SRV} {ckpt_path}"
    p = subprocess.run(
        [
            str(BIN),
            "--coevol166",
            "exact_regret",
            "othello6",
            str(n_pos),
            "166091",
            str(budget_us),
            ctrl,
            obs_k,
            obs_p,
            gpu_cmd,
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    return float(
        json.loads(p.stdout.strip().splitlines()[-1])["mean_exact_simple_regret"]
    )


def exact_regret_pons_connect4(ckpt_path, dev, n_pos=40):
    """Exact Pons c4solver simple regret of checkpoint's legal-move policy argmax across 40 Connect4 test openings."""
    rng = np.random.default_rng(166094)
    histories, states = [], []

    # Build 40 valid non-terminal Connect4 openings (4..10 plies)
    def apply_c4(board, col, player):
        for r in range(6):
            if board[r, col] == 0:
                board[r, col] = player
                return r
        return -1

    def has_win(board, p):
        for r in range(6):
            for c in range(7):
                if board[r, c] != p:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    ok = True
                    for k in range(1, 4):
                        rr, cc = r + dr * k, c + dc * k
                        if not (0 <= rr < 6 and 0 <= cc < 7 and board[rr, cc] == p):
                            ok = False
                            break
                    if ok:
                        return True
        return False

    attempts = 0
    while len(histories) < n_pos and attempts < n_pos * 10:
        attempts += 1
        board = np.zeros((6, 7), dtype=np.int8)
        hist = []
        player = 1
        plies = int(rng.integers(4, 11))
        ok = True
        for _ in range(plies):
            legal = [c for c in range(7) if board[5, c] == 0]
            if not legal:
                ok = False
                break
            col = int(rng.choice(legal))
            apply_c4(board, col, player)
            hist.append(col)
            if has_win(board, player):
                ok = False
                break
            player = -player
        if not ok:
            continue
        legal = [c for c in range(7) if board[5, c] == 0]
        if len(legal) < 2:
            continue
        # Build canonical 2-plane encoding matching Rust Gravity (plane0=current player, plane1=opp)
        p0 = (board == player).astype(np.float32).reshape(-1)
        p1 = (board == -player).astype(np.float32).reshape(-1)
        planes = np.concatenate([p0, p1]).tolist()
        histories.append(hist)
        states.append(
            dict(
                lane="gravity_connect4",
                player=player,
                ply=len(hist),
                n_actions=7,
                legal=legal,
                planes=planes,
            )
        )

    # Query exact Pons c4solver (-a -b 7x6_small.book)
    seqs = ["".join(str(a + 1) for a in h) for h in histories]
    r = subprocess.run(
        [
            str(EXT_RT / "pons/c4solver"),
            "-a",
            "-b",
            str(EXT_RT / "pons/7x6_small.book"),
        ],
        input="\n".join(seqs) + "\n",
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    pons_scores = []
    for line in r.stdout.strip().splitlines():
        toks = line.split()
        pons_scores.append(list(map(int, toks[1:])))

    blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = Q.build_gpu_model(
        blob["arch"],
        se_mode=blob.get("se_mode", "channel"),
        K=blob.get("K", 16),
        d=blob.get("d", 128),
    ).to(dev)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    graphs = [Q.parse_item_to_graph(s) for s in states]
    batch = Q.collate_graphs(graphs, dev)
    with torch.no_grad():
        logits = model(batch)["logits"].float().cpu().numpy()

    regrets, opt_hits = [], []
    for i, (st, vals) in enumerate(zip(states, pons_scores)):
        leg = st["legal"]
        chosen_col = leg[int(np.argmax(logits[i, : len(leg)]))]
        best_v = max(vals[c] for c in leg)
        ch_v = vals[chosen_col]
        # Exact WDL simple regret in [0, 2]
        wdl = lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
        regrets.append(wdl(best_v) - wdl(ch_v))
        opt_hits.append(1.0 if wdl(ch_v) == wdl(best_v) else 0.0)
    return dict(
        mean_exact_wdl_regret=float(np.mean(regrets)),
        optimal_wdl_rate=float(np.mean(opt_hits)),
        positions=len(regrets),
    )


def run_segregated_external_diag(ckpt_gen0, ckpt_gen2, dev):
    """Strictly segregated external-engine diagnostic (diagnostic_only=True; ZERO MathHarness empirical credit)."""
    os_site = next((EXT_RT / "open_spiel/venv/lib").glob("python*/site-packages"))
    if str(os_site) not in sys.path:
        sys.path.insert(0, str(os_site))
    import pyspiel

    def load_m(p):
        b = torch.load(p, map_location=dev, weights_only=False)
        m = Q.build_gpu_model(
            b["arch"],
            se_mode=b.get("se_mode", "channel"),
            K=b.get("K", 16),
            d=b.get("d", 128),
        ).to(dev)
        m.load_state_dict(b["state_dict"])
        m.eval()
        return m

    m0, m2 = load_m(ckpt_gen0), load_m(ckpt_gen2)

    # 1. Exact Pons Connect4 alignment (Gen0 vs Gen2)
    pons_g0 = exact_regret_pons_connect4(ckpt_gen0, dev, n_pos=40)
    pons_g2 = exact_regret_pons_connect4(ckpt_gen2, dev, n_pos=40)

    # 2. OpenSpiel Othello8 policy-guided play vs random/greedy OpenSpiel baseline (12 color-swapped games)
    g_oth = pyspiel.load_game("othello")
    rng = np.random.default_rng(166099)

    def eval_oth8(model):
        wins, draws, losses = 0, 0, 0
        for g_idx in range(12):
            st = g_oth.new_initial_state()
            m_side = g_idx % 2
            while not st.is_terminal():
                leg = st.legal_actions()
                if len(leg) == 1:
                    st.apply_action(leg[0])
                    continue
                if st.current_player() == m_side:
                    obs = np.array(st.observation_tensor(), dtype=np.float32).reshape(
                        3, 64
                    )
                    # Canonical planes: cur player, opp player
                    p_cur = obs[m_side]
                    p_opp = obs[1 - m_side]
                    item = dict(
                        lane="othello8",
                        player=1 if m_side == 0 else -1,
                        ply=60 - int(obs[2].sum()),
                        n_actions=65,
                        legal=leg,
                        planes=np.concatenate([p_cur, p_opp]).tolist(),
                    )
                    batch = Q.collate_graphs([Q.parse_item_to_graph(item)], dev)
                    with torch.no_grad():
                        a = leg[int(model(batch)["logits"][0, : len(leg)].argmax())]
                    st.apply_action(a)
                else:
                    # Simple mobility-greedy OpenSpiel opponent (deterministic tie-break)
                    best_a = max(
                        leg,
                        key=lambda mv: (
                            -len(st.child(mv).legal_actions()) + rng.uniform(0, 0.25)
                        ),
                    )
                    st.apply_action(best_a)
            ret = float(st.returns()[m_side])
            if ret > 0:
                wins += 1
            elif ret < 0:
                losses += 1
            else:
                draws += 1
        return dict(
            games=12,
            wins=wins,
            draws=draws,
            losses=losses,
            score=(wins + 0.5 * draws) / 12.0,
        )

    oth8_g0 = eval_oth8(m0)
    oth8_g2 = eval_oth8(m2)

    # 3. GNU Go 3.8 Chinese-rules midgame pass-collapse safety & top-1 agreement check on go9_cn
    gnugo = subprocess.Popen(
        [
            str(EXT_RT / "gnugo/gnugo"),
            "--mode",
            "gtp",
            "--chinese-rules",
            "--level",
            "1",
            "--seed",
            "16609",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    def gtp(cmd):
        gnugo.stdin.write(cmd + "\n")
        gnugo.stdin.flush()
        out = []
        while True:
            ln = gnugo.stdout.readline()
            if ln == "\n" or ln == "":
                break
            out.append(ln.strip())
        return " ".join(out).lstrip("= ").strip()

    gtp("boardsize 9")
    gtp("komi 7.5")
    gtp("clear_board")
    # Generate 15 GNU Go midgame states and measure Gen0 vs Gen2 midgame pass probability (STN barrier audit!)
    letters = "ABCDEFGHJ"
    board = np.zeros((9, 9), dtype=np.int8)
    pass_probs_g0, pass_probs_g2 = [], []
    side = 1
    for ply in range(18):
        col = "black" if side == 1 else "white"
        mv = gtp(f"genmove {col}").upper()
        if mv in ("PASS", "RESIGN") or len(mv) < 2:
            break
        c_i = letters.index(mv[0]) if mv[0] in letters else -1
        r_i = int(mv[1:]) - 1 if mv[1:].isdigit() else -1
        if 0 <= r_i < 9 and 0 <= c_i < 9:
            board[r_i, c_i] = side
        side = -side
        if ply >= 3:
            legal = [
                r * 9 + c for r in range(9) for c in range(9) if board[r, c] == 0
            ] + [81]
            planes = np.concatenate(
                [
                    (board == side).astype(np.float32).reshape(-1),
                    (board == -side).astype(np.float32).reshape(-1),
                ]
            ).tolist()
            item = dict(
                lane="go9_cn",
                player=side,
                ply=ply + 1,
                n_actions=82,
                legal=legal,
                planes=planes,
            )
            batch = Q.collate_graphs([Q.parse_item_to_graph(item)], dev)
            with torch.no_grad():
                p0 = torch.softmax(
                    m0(batch)["logits"][0, : len(legal)].float(), dim=-1
                )[-1].item()
                p2 = torch.softmax(
                    m2(batch)["logits"][0, : len(legal)].float(), dim=-1
                )[-1].item()
            pass_probs_g0.append(p0)
            pass_probs_g2.append(p2)
    try:
        gtp("quit")
        gnugo.wait(timeout=5)
    except Exception:
        gnugo.kill()
        gnugo.wait()

    # 4. MoHex 2.0 GTP smoke alignment on hex5 (10 openings)
    mohex = subprocess.Popen(
        [str(EXT_RT / "mohex/mohex")],
        cwd=str(EXT_RT / "mohex"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    def mgtp(cmd):
        mohex.stdin.write(cmd + "\n")
        mohex.stdin.flush()
        out = []
        while True:
            ln = mohex.stdout.readline()
            if ln == "\n" or ln == "":
                break
            out.append(ln.strip())
        return " ".join(out).lstrip("= ").strip()

    mgtp("boardsize 5")
    mgtp("param_mohex max_games 128")
    mgtp("param_mohex num_threads 1")
    mgtp("param_mohex reuse_subtree 0")
    mgtp("clear_board")
    hex_board = np.zeros((5, 5), dtype=np.int8)
    hex_top3_g0, hex_top3_g2 = [], []
    hletters = "abcde"
    side = 1
    for ply in range(10):
        col = "black" if side == 1 else "white"
        mv = mgtp(f"genmove {col}").lower()
        if mv in ("resign", "swap-pieces") or len(mv) < 2 or mv[0] not in hletters:
            break
        c_i, r_i = hletters.index(mv[0]), int(mv[1:]) - 1
        mo_a = r_i * 5 + c_i
        legal = [r * 5 + c for r in range(5) for c in range(5) if hex_board[r, c] == 0]
        if mo_a in legal and len(legal) >= 4:
            planes = np.concatenate(
                [
                    (hex_board == side).astype(np.float32).reshape(-1),
                    (hex_board == -side).astype(np.float32).reshape(-1),
                ]
            ).tolist()
            item = dict(
                lane="hex5",
                player=side,
                ply=ply,
                n_actions=25,
                legal=legal,
                planes=planes,
            )
            batch = Q.collate_graphs([Q.parse_item_to_graph(item)], dev)
            with torch.no_grad():
                l0 = m0(batch)["logits"][0, : len(legal)].float().cpu().numpy()
                l2 = m2(batch)["logits"][0, : len(legal)].float().cpu().numpy()
            top3_0 = {legal[idx] for idx in np.argsort(-l0)[:3]}
            top3_2 = {legal[idx] for idx in np.argsort(-l2)[:3]}
            hex_top3_g0.append(1.0 if mo_a in top3_0 else 0.0)
            hex_top3_g2.append(1.0 if mo_a in top3_2 else 0.0)
        hex_board[r_i, c_i] = side
        side = -side
    try:
        if mohex.poll() is None:
            mgtp("quit")
            mohex.wait(timeout=5)
    except Exception:
        try:
            mohex.kill()
            mohex.wait(timeout=3)
        except Exception:
            pass

    return dict(
        schema="origin166_external_diag/v1",
        diagnostic_only=True,
        never_mixed_into_mathharness_empirical_scores=True,
        pons_connect4_exact=dict(gen0=pons_g0, gen2_qcn_coevol=pons_g2),
        openspiel_othello8_vs_mobility=dict(gen0=oth8_g0, gen2_qcn_coevol=oth8_g2),
        gnugo38_go9cn_midgame_pass_prob=dict(
            positions=len(pass_probs_g2),
            gen0_mean_pass_prob=float(np.mean(pass_probs_g0)) if pass_probs_g0 else 0.0,
            gen2_mean_pass_prob=float(np.mean(pass_probs_g2)) if pass_probs_g2 else 0.0,
        ),
        mohex20_hex5_top3_agreement=dict(
            positions=len(hex_top3_g2),
            gen0_top3_rate=float(np.mean(hex_top3_g0)) if hex_top3_g0 else 0.0,
            gen2_top3_rate=float(np.mean(hex_top3_g2)) if hex_top3_g2 else 0.0,
        ),
    )


def main():
    c0, w0 = time.process_time() + children_cpu(), time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.cuda.init()
    _ = torch.zeros(1, device=dev)

    # 1. Identical random Gen0 seeds (strictly I9=0 zero teacher!)
    torch.manual_seed(16609)
    m_res0 = Q.build_gpu_model("resnet_se", se_mode="none", K=16, d=128)
    gen0_res = CKPT / "gen0_resnet_se.pt"
    save_ckpt(gen0_res, "resnet_se", "none", m_res0)

    torch.manual_seed(16609)
    m_qcn0 = Q.build_gpu_model("qcn_rt_direct_se", se_mode="local_mod", K=16, d=128)
    gen0_qcn = CKPT / "gen0_qcn_rt_direct_se.pt"
    save_ckpt(gen0_qcn, "qcn_rt_direct_se", "local_mod", m_qcn0)

    obs_pctm_init = str(
        RUN / "exp_b_observers166" / "obs_plastic_ctm.bin"
    )  # 100% teacher-free from Exp A/B!
    arms_spec = [
        ("resnet_base", "resnet_se", "none", gen0_res, "fixed_v5eb", "stat", "none"),
        (
            "resnet_coevol",
            "resnet_se",
            "none",
            gen0_res,
            "event_driven",
            "plastic_ctm",
            obs_pctm_init,
        ),
        (
            "qcn_base",
            "qcn_rt_direct_se",
            "local_mod",
            gen0_qcn,
            "fixed_v5eb",
            "stat",
            "none",
        ),
        (
            "qcn_coevol",
            "qcn_rt_direct_se",
            "local_mod",
            gen0_qcn,
            "event_driven",
            "plastic_ctm",
            obs_pctm_init,
        ),
    ]

    # 2. Run 2 teacher-free self-play co-evolution generations (Gen0 -> Gen1 -> Gen2), recording exact positions & wall-clock time
    arm_logs = {}
    arm_raw_gen1 = {}
    arm_raw_gen2 = {}
    total_gpu_s = 0.0

    for arm, arch, se_mode, init_p, ctrl, okind, opath in arms_spec:
        cur_ckpt = init_p
        cum_wall = 0.0
        cum_pos = 0
        gens = []
        # Gen 1 self-play + train
        raw1, sp_w1 = gen_selfplay_gen(
            arm, 1, ctrl, okind, opath, cur_ckpt, budget_us=9000
        )
        pos1 = sum(len(v) for v in raw1.values())
        m1, g_s1, tr_w1, ep1 = train_from_init(
            arch, se_mode, cur_ckpt, raw1, dev, epochs=16, seed=166091
        )
        total_gpu_s += g_s1
        c1_path = CKPT / f"{arm}_gen1.pt"
        save_ckpt(c1_path, arch, se_mode, m1)
        cum_wall += sp_w1 + tr_w1
        cum_pos += pos1
        gens.append(
            dict(
                gen=1,
                positions=pos1,
                sp_wall_s=sp_w1,
                train_wall_s=tr_w1,
                gpu_s=g_s1,
                cum_wall_s=cum_wall,
            )
        )
        arm_raw_gen1[arm] = raw1
        print(
            f"EXP_F {arm:14s} Gen1 | pos={pos1:4d} sp={sp_w1:.1f}s tr={tr_w1:.1f}s cum={cum_wall:.1f}s",
            flush=True,
        )

        # Gen 2 self-play + cumulative replay train
        raw2, sp_w2 = gen_selfplay_gen(
            arm, 2, ctrl, okind, opath, c1_path, budget_us=9000
        )
        pos2 = sum(len(v) for v in raw2.values())
        merged = {ln: raw1[ln] + raw2[ln] for ln, _, _ in LANES5}
        m2, g_s2, tr_w2, ep2 = train_from_init(
            arch, se_mode, c1_path, merged, dev, epochs=18, seed=166092
        )
        total_gpu_s += g_s2
        c2_path = CKPT / f"{arm}_gen2.pt"
        save_ckpt(c2_path, arch, se_mode, m2)
        cum_wall += sp_w2 + tr_w2
        cum_pos += pos2
        gens.append(
            dict(
                gen=2,
                positions=pos2,
                sp_wall_s=sp_w2,
                train_wall_s=tr_w2,
                gpu_s=g_s2,
                cum_wall_s=cum_wall,
            )
        )
        arm_raw_gen2[arm] = merged
        arm_logs[arm] = dict(
            arch=arch,
            se_mode=se_mode,
            ctrl=ctrl,
            obs=okind,
            total_positions=cum_pos,
            total_wall_s=cum_wall,
            gen1_ckpt=str(c1_path),
            gen2_ckpt=str(c2_path),
            gens=gens,
        )
        print(
            f"EXP_F {arm:14s} Gen2 | pos={cum_pos:4d} sp={sp_w2:.1f}s tr={tr_w2:.1f}s cum={cum_wall:.1f}s",
            flush=True,
        )

    # 3. REGIME 1 — STRICT EQUAL SELF-PLAY POSITION COUNT CHECKPOINTS (P13)
    eq_pos_counts = {
        ln: min(len(arm_raw_gen2[a][ln]) for a, *_ in arms_spec) for ln, _, _ in LANES5
    }
    eq_pos_total = sum(eq_pos_counts.values())
    eqpos_ckpts = {}
    for arm, arch, se_mode, init_p, *_ in arms_spec:
        sub_data = {
            ln: arm_raw_gen2[arm][ln][: eq_pos_counts[ln]] for ln, _, _ in LANES5
        }
        m_eq, g_eq, _, _ = train_from_init(
            arch, se_mode, init_p, sub_data, dev, epochs=22, seed=166093
        )
        total_gpu_s += g_eq
        p_eq = CKPT / f"{arm}_eqpos.pt"
        save_ckpt(p_eq, arch, se_mode, m_eq)
        eqpos_ckpts[arm] = p_eq
    print(
        f"EQPOS_TRAINED total_pos_per_arm={eq_pos_total} per_lane={eq_pos_counts}",
        flush=True,
    )

    # Evaluate P13: CoEvol-trained vs Baseline-trained checkpoints at identical neutral search (fixed_v5eb+stat) + exact oracle regret!
    p13_res_match = arena_5fam(
        "fixed_v5eb",
        "stat",
        "none",
        eqpos_ckpts["resnet_coevol"],
        "fixed_v5eb",
        "stat",
        "none",
        eqpos_ckpts["resnet_base"],
        n_pairs=6,
        budget_us=8000,
        seed_base=166910,
    )
    p13_qcn_match = arena_5fam(
        "fixed_v5eb",
        "stat",
        "none",
        eqpos_ckpts["qcn_coevol"],
        "fixed_v5eb",
        "stat",
        "none",
        eqpos_ckpts["qcn_base"],
        n_pairs=6,
        budget_us=8000,
        seed_base=166920,
    )
    p13_macro_score = 0.5 * (
        p13_res_match["macro_score_a"] + p13_qcn_match["macro_score_a"]
    )

    # Exact-oracle simple regret on Othello6 & Pons Connect4
    oth_reg = {a: exact_regret_othello6(eqpos_ckpts[a]) for a, *_ in arms_spec}
    c4_reg = {
        a: exact_regret_pons_connect4(eqpos_ckpts[a], dev, n_pos=40)
        for a, *_ in arms_spec
    }
    coevol_oth = 0.5 * (oth_reg["resnet_coevol"] + oth_reg["qcn_coevol"])
    base_oth = 0.5 * (oth_reg["resnet_base"] + oth_reg["qcn_base"])
    coevol_c4 = 0.5 * (
        c4_reg["resnet_coevol"]["mean_exact_wdl_regret"]
        + c4_reg["qcn_coevol"]["mean_exact_wdl_regret"]
    )
    base_c4 = 0.5 * (
        c4_reg["resnet_base"]["mean_exact_wdl_regret"]
        + c4_reg["qcn_base"]["mean_exact_wdl_regret"]
    )
    print(
        f"P13_EQPOS macro={p13_macro_score:.4f} (res={p13_res_match['macro_score_a']:.4f}, qcn={p13_qcn_match['macro_score_a']:.4f}) "
        f"| oth6_reg coevol={coevol_oth:.4f} vs base={base_oth:.4f} | c4_reg coevol={coevol_c4:.4f} vs base={base_c4:.4f}",
        flush=True,
    )

    # 4. REGIME 2 — STRICT EQUAL TOTAL WALL-CLOCK TIME COMPARISON (P14): QCN-RT-Direct-SE + CoEvol vs ResNet-SE + Baseline
    t_res_base = arm_logs["resnet_base"]["total_wall_s"]
    t_qcn_coevol = arm_logs["qcn_coevol"]["total_wall_s"]
    target_wall_s = min(t_res_base, t_qcn_coevol)
    # Select or wall-cap checkpoint so BOTH arms sit at <= target_wall_s
    qcn_eqwall_ckpt = CKPT / "qcn_coevol_gen2.pt"
    res_eqwall_ckpt = CKPT / "resnet_base_gen2.pt"
    if t_qcn_coevol > t_res_base * 1.05:
        # Cap qcn_coevol Gen2 training/replay to strictly match resnet_base wall time!
        rem_tr = max(
            t_res_base
            - arm_logs["qcn_coevol"]["gens"][0]["cum_wall_s"]
            - arm_logs["qcn_coevol"]["gens"][1]["sp_wall_s"],
            2.0,
        )
        if rem_tr < 3.0:
            qcn_eqwall_ckpt = CKPT / "qcn_coevol_gen1.pt"
            t_qcn_matched = arm_logs["qcn_coevol"]["gens"][0]["cum_wall_s"]
        else:
            m_qw, g_qw, w_qw, _ = train_from_init(
                "qcn_rt_direct_se",
                "local_mod",
                CKPT / "qcn_coevol_gen1.pt",
                arm_raw_gen2["qcn_coevol"],
                dev,
                epochs=18,
                seed=166094,
                max_wall_s=rem_tr,
            )
            total_gpu_s += g_qw
            qcn_eqwall_ckpt = CKPT / "qcn_coevol_eqwall.pt"
            save_ckpt(qcn_eqwall_ckpt, "qcn_rt_direct_se", "local_mod", m_qw)
            t_qcn_matched = (
                arm_logs["qcn_coevol"]["gens"][0]["cum_wall_s"]
                + arm_logs["qcn_coevol"]["gens"][1]["sp_wall_s"]
                + w_qw
            )
        t_res_matched = t_res_base
    elif t_qcn_coevol < t_res_base * 0.95:
        # Equal total wall-clock fairness: qcn_coevol finished faster, so give it the remaining wall-clock budget up to t_res_base!
        rem_wall = max(t_res_base - t_qcn_coevol, 2.0)
        m_qw, g_qw, w_qw, _ = train_from_init(
            "qcn_rt_direct_se",
            "local_mod",
            CKPT / "qcn_coevol_gen2.pt",
            arm_raw_gen2["qcn_coevol"],
            dev,
            epochs=24,
            seed=166095,
            max_wall_s=rem_wall,
        )
        total_gpu_s += g_qw
        qcn_eqwall_ckpt = CKPT / "qcn_coevol_eqwall.pt"
        save_ckpt(qcn_eqwall_ckpt, "qcn_rt_direct_se", "local_mod", m_qw)
        t_qcn_matched = t_qcn_coevol + w_qw
        t_res_matched = t_res_base
    else:
        t_qcn_matched = t_qcn_coevol
        t_res_matched = t_res_base

    p14_match = arena_5fam(
        "event_driven",
        "plastic_ctm",
        obs_pctm_init,
        qcn_eqwall_ckpt,
        "fixed_v5eb",
        "stat",
        "none",
        res_eqwall_ckpt,
        n_pairs=6,
        budget_us=8000,
        seed_base=166950,
    )
    # Also check Gen2 vs Gen0 ab-initio self-play improvement for QCN-CoEvol
    gen2_vs_gen0 = arena_5fam(
        "event_driven",
        "plastic_ctm",
        obs_pctm_init,
        CKPT / "qcn_coevol_gen2.pt",
        "event_driven",
        "plastic_ctm",
        obs_pctm_init,
        gen0_qcn,
        n_pairs=6,
        budget_us=8000,
        seed_base=166980,
    )
    print(
        f"P14_EQWALL macro={p14_match['macro_score_a']:.4f} (wall qcn={t_qcn_matched:.1f}s vs res={t_res_matched:.1f}s) "
        f"| Gen2_vs_Gen0={gen2_vs_gen0['macro_score_a']:.4f}",
        flush=True,
    )

    # 5. Segregated External-Engine Diagnostics (diagnostic_only=True; ZERO MathHarness credit!)
    ext_diag = run_segregated_external_diag(gen0_qcn, CKPT / "qcn_coevol_gen2.pt", dev)
    (OUT / "EXTERNAL_DIAG166.json").write_text(
        json.dumps(ext_diag, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXTERNAL_DIAG166:",
        json.dumps(
            dict(
                pons_opt_g0=ext_diag["pons_connect4_exact"]["gen0"]["optimal_wdl_rate"],
                pons_opt_g2=ext_diag["pons_connect4_exact"]["gen2_qcn_coevol"][
                    "optimal_wdl_rate"
                ],
                oth8_g0=ext_diag["openspiel_othello8_vs_mobility"]["gen0"]["score"],
                oth8_g2=ext_diag["openspiel_othello8_vs_mobility"]["gen2_qcn_coevol"][
                    "score"
                ],
                go_pass_g2=ext_diag["gnugo38_go9cn_midgame_pass_prob"][
                    "gen2_mean_pass_prob"
                ],
            )
        ),
        flush=True,
    )

    cpu_s = (time.process_time() + children_cpu()) - c0
    wall_s = time.perf_counter() - w0

    p13_held = bool(
        p13_macro_score > 0.53 and (coevol_oth < base_oth or coevol_c4 < base_c4)
    )
    p14_held = bool(p14_match["macro_score_a"] > 0.53)

    summary = dict(
        schema="origin166_exp_f_learning/v1",
        i9_zero_teacher=True,
        teacher_files_loaded=0,
        families=[f for _, f, _ in LANES5],
        arms=arm_logs,
        equal_position_regime=dict(
            positions_per_arm=eq_pos_total,
            positions_per_lane=eq_pos_counts,
            resnet_coevol_vs_base=p13_res_match,
            qcn_coevol_vs_base=p13_qcn_match,
            macro_coevol_vs_base=p13_macro_score,
            exact_regret_othello6=oth_reg,
            exact_regret_pons_connect4=c4_reg,
            coevol_mean_othello6_regret=coevol_oth,
            base_mean_othello6_regret=base_oth,
            coevol_mean_connect4_regret=coevol_c4,
            base_mean_connect4_regret=base_c4,
        ),
        equal_wall_clock_regime=dict(
            qcn_coevol_wall_s=t_qcn_matched,
            resnet_base_wall_s=t_res_matched,
            qcn_coevol_vs_resnet_base=p14_match,
            qcn_coevol_gen2_vs_gen0=gen2_vs_gen0,
        ),
        external_diagnostic_ref="exp_f_learning166/EXTERNAL_DIAG166.json",
        p13_held=p13_held,
        p14_held=p14_held,
        science_gpu_seconds=total_gpu_s,
        science_host_cpu_seconds=cpu_s,
        wall_seconds=wall_s,
    )
    (OUT / "LEARNING166.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXP_F_DONE",
        json.dumps(
            dict(
                p13=p13_held,
                p14=p14_held,
                p13_macro=round(p13_macro_score, 4),
                p14_macro=round(p14_match["macro_score_a"], 4),
                gpu_s=round(total_gpu_s, 2),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
