#!/usr/bin/env python3
"""Origin166 C05 (Experiment C): Teacher-Free GPU QCN-RT Suite, Exact Algebraic Equivariance,
Large-Board Complexity, Capsule Rank & Generalized SE Ablation, and Section-13 Tail Regret Study.
"""

import concurrent.futures
import gzip
import json
import math
import os
import resource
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

ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
BIN = RUN / "native166" / "mcts_demo166"
OUT = RUN / "exp_c_gpu_arch166"
OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

COEVOL9_SP = (
    ("tictactoe", 26, 2000),
    ("othello6", 18, 3000),
    ("othello8", 10, 4000),
    ("gravity_connect4", 18, 3000),
    ("hex5", 20, 3000),
    ("chess", 10, 4000),
    ("gomoku7", 18, 3000),
    ("gomoku15_omok", 10, 4000),
    ("go9_cn", 12, 4000),
)


def gen_selfplay_lane(item):
    lane, n_games, budget_us = item
    out_gz = OUT / f"sp_{lane}.jsonl.gz"
    if not out_gz.exists():
        seed = 1660500 + sum(ord(c) for c in lane)
        p = subprocess.run(
            [
                str(BIN),
                "--coevol166",
                "selfplay_data",
                lane,
                str(n_games),
                str(seed),
                "fixed_v5eb",
                "stat",
                "none",
                "none",
                str(budget_us),
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
        with gzip.open(out_gz, "wt") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    else:
        with gzip.open(out_gz, "rt") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
    return lane, rows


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
        if s > 0:
            pi /= s
        else:
            pi[:] = 1.0 / L
        qs = np.zeros(L, dtype=np.float32)
        q_mask = np.zeros(L, dtype=np.bool_)
        for a, qv in r["action_qs"]:
            if int(a) in idx_map:
                qs[idx_map[int(a)]] = float(qv)
                q_mask[idx_map[int(a)]] = True
        ex.append(
            dict(
                lane=r["lane"],
                game_id=r["game_id"],
                graph=g,
                pi=pi,
                qs=qs,
                q_mask=q_mask,
                val=float(r["value_target"]),
                max_pi=float(pi.max()),
                is_go_mid=(r["lane"] == "go9_cn" and r["ply"] < 50),
            )
        )
    return ex


def collate_supervised(examples, device):
    b = Q.collate_graphs([e["graph"] for e in examples], device)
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
    b["pi"] = pi.to(device)
    b["qs"] = qs.to(device)
    b["qm"] = qm.to(device)
    b["val"] = val.to(device)
    b["go_mid"] = go_mid.to(device)
    return b


def train_and_eval_arch(
    arch,
    train_ex,
    test_ex,
    dev,
    se_mode="channel",
    K=16,
    epochs=24,
    seed=16605,
    save_name=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Q.build_gpu_model(arch, se_mode=se_mode, K=K, d=128).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    # Group by lane for homogeneous fast batching without oversized padding
    tr_by_lane = {}
    for e in train_ex:
        tr_by_lane.setdefault(e["lane"], []).append(e)
    te_by_lane = {}
    for e in test_ex:
        te_by_lane.setdefault(e["lane"], []).append(e)

    rng = np.random.default_rng(seed)
    bs = 48
    for ep in range(epochs):
        model.train()
        lanes_order = list(tr_by_lane.keys())
        rng.shuffle(lanes_order)
        for ln in lanes_order:
            arr = tr_by_lane[ln]
            idx = rng.permutation(len(arr))
            for i in range(0, len(arr), bs):
                sub = [arr[j] for j in idx[i : i + bs]]
                if len(sub) < 2:
                    continue
                batch = collate_supervised(sub, dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                ):
                    out = model(batch)
                    # Policy KL/CE strictly on legal moves
                    log_p = F.log_softmax(out["logits"].float(), dim=-1)
                    pol_loss = (
                        -(batch["pi"] * log_p * batch["M"].float()).sum(dim=-1).mean()
                    )
                    val_loss = F.mse_loss(out["value"].float(), batch["val"])
                    # Action-value Huber loss on visited actions (grounds §13 tail error directly!)
                    if batch["qm"].any():
                        q_loss = F.smooth_l1_loss(
                            out["q_pred"].float()[batch["qm"]],
                            batch["qs"][batch["qm"]],
                            beta=0.1,
                        )
                    else:
                        q_loss = torch.tensor(0.0, device=dev)
                    # Capsule Gram-orthogonality regularizer (prevents capsule collapse without any teacher)
                    caps = out["capsules"].float()
                    cn = F.normalize(caps, dim=-1)
                    gram = torch.bmm(cn, cn.transpose(1, 2))
                    eye = torch.eye(gram.size(1), device=dev).unsqueeze(0)
                    orth_loss = ((gram - eye) ** 2).mean()
                    # Go midgame STN pass-stopping barrier (Origin165 verified repair)
                    pass_mask = (
                        (batch["A_type"] == 7)
                        & batch["M"]
                        & batch["go_mid"].unsqueeze(1)
                    )
                    if pass_mask.any():
                        probs = torch.softmax(out["logits"].float(), dim=-1)
                        stn_loss = probs[pass_mask].mean()
                    else:
                        stn_loss = torch.tensor(0.0, device=dev)
                    loss = (
                        pol_loss
                        + 1.5 * val_loss
                        + 1.2 * q_loss
                        + 0.05 * orth_loss
                        + 0.5 * stn_loss
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

    # Held-out test evaluation (value MSE, policy CE, top-1 accuracy, forced-move error, §13 tail action-value error!)
    model.eval()
    val_sq, pol_ce, top1_ok, forced_err, all_q_abs, ranks = [], [], [], [], [], []
    with torch.no_grad():
        for ln, arr in te_by_lane.items():
            for i in range(0, len(arr), bs):
                sub = arr[i : i + bs]
                batch = collate_supervised(sub, dev)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                ):
                    out = model(batch)
                val_sq.extend(
                    ((out["value"].float() - batch["val"]) ** 2).cpu().tolist()
                )
                log_p = F.log_softmax(out["logits"].float(), dim=-1)
                ce = -(batch["pi"] * log_p * batch["M"].float()).sum(dim=-1)
                pol_ce.extend(ce.cpu().tolist())
                pred_a = out["logits"].float().argmax(dim=-1)
                targ_a = batch["pi"].argmax(dim=-1)
                eq = (pred_a == targ_a).float().cpu().tolist()
                top1_ok.extend(eq)
                for j, e in enumerate(sub):
                    if e["max_pi"] >= 0.45:  # forced / tactical concentration root
                        forced_err.append(1.0 - eq[j])
                if batch["qm"].any():
                    q_abs = (
                        (out["q_pred"].float()[batch["qm"]] - batch["qs"][batch["qm"]])
                        .abs()
                        .cpu()
                        .tolist()
                    )
                    all_q_abs.extend(q_abs)
                ranks.append(Q.capsule_effective_rank(out["capsules"]))

    # Large-board (gomoku15_omok N=225) batch-32 GPU latency & VRAM benchmark
    n225_lat_ms, peak_vram_mib = 0.0, 0.0
    if "gomoku15_omok" in te_by_lane and len(te_by_lane["gomoku15_omok"]) >= 4:
        sample32 = (te_by_lane["gomoku15_omok"] * 10)[:32]
        b32 = collate_supervised(sample32, dev)
        torch.cuda.reset_peak_memory_stats(dev)
        with (
            torch.no_grad(),
            torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ),
        ):
            _ = model(b32)
        torch.cuda.synchronize(dev)
        lats = []
        for _ in range(25):
            t0 = time.perf_counter()
            with (
                torch.no_grad(),
                torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                ),
            ):
                _ = model(b32)
            torch.cuda.synchronize(dev)
            lats.append((time.perf_counter() - t0) * 1e3)
        n225_lat_ms = float(np.median(lats))
        peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024))

    if save_name:
        torch.save(
            dict(
                arch=arch,
                se_mode=se_mode,
                K=K,
                d=128,
                state_dict={k: v.cpu() for k, v in model.state_dict().items()},
            ),
            CKPT_DIR / save_name,
        )

    q_arr = np.asarray(all_q_abs, dtype=np.float64) if all_q_abs else np.array([0.0])
    return dict(
        arch=arch,
        se_mode=se_mode,
        K=K,
        params=n_params,
        val_mse=float(np.mean(val_sq)),
        pol_ce=float(np.mean(pol_ce)),
        top1_acc=float(np.mean(top1_ok)),
        forced_move_err=float(np.mean(forced_err)) if forced_err else 0.0,
        q_abs_mean=float(np.mean(q_arr)),
        q_abs_p95=float(np.quantile(q_arr, 0.95)),
        q_abs_p99=float(np.quantile(q_arr, 0.99)),
        capsule_eff_rank=float(np.mean(ranks)),
        n225_bs32_latency_ms=n225_lat_ms,
        n225_bs32_peak_vram_mib=peak_vram_mib,
    )


def main():
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0, w0 = time.process_time() + ru0.ru_utime + ru0.ru_stime, time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.cuda.init()
    _ = torch.zeros(1, device=dev)

    # 1. Generate teacher-free (I9=0) self-play data across all 9 lanes (7 families)
    raw_by_lane = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for lane, rows in ex.map(gen_selfplay_lane, COEVOL9_SP):
            raw_by_lane[lane] = rows
            print(f"SP_DATA {lane:17s} | positions={len(rows)}", flush=True)

    train_ex, test_ex = [], []
    for lane, rows in raw_by_lane.items():
        exs = prepare_examples(rows)
        for e in exs:
            if e["game_id"] % 5 == 0:
                test_ex.append(e)
            else:
                train_ex.append(e)
    print(
        f"GPU_DATASET total={len(train_ex) + len(test_ex)} train={len(train_ex)} test={len(test_ex)}",
        flush=True,
    )

    t_gpu0 = torch.cuda.Event(enable_timing=True)
    t_gpu1 = torch.cuda.Event(enable_timing=True)
    t_gpu0.record()

    # 2. Exact algebraic equivariance & legality mask verification (P6)
    eq_model = Q.build_gpu_model("qcn_rt_direct_se", se_mode="channel", K=16, d=128).to(
        dev
    )
    equiv = Q.verify_equivariance_all7(eq_model, dev)
    print("EQUIVARIANCE_7FAM:", equiv, flush=True)
    assert equiv["pass_"], equiv

    # 3. Benchmark all 7 GPU architecture variants (shared-weight across all 7 families!) + SE ablations
    configs = [
        ("resnet_se", "resnet_se", "none", 16, "resnet_se_shared7.pt"),
        ("token_transformer", "token_transformer", "none", 16, None),
        ("qcn_only", "qcn_only", "none", 16, None),
        ("qcn_rt_global", "qcn_rt_global", "none", 16, "qcn_rt_global_shared7.pt"),
        ("qcn_rt_direct", "qcn_rt_direct", "none", 16, "qcn_rt_direct_shared7.pt"),
        (
            "qcn_rt_direct_se_ch",
            "qcn_rt_direct_se",
            "channel",
            16,
            "qcn_rt_direct_se_shared7.pt",
        ),
        ("qcn_rt_direct_se_grp", "qcn_rt_direct_se", "group", 16, None),
        ("qcn_rt_direct_se_loc", "qcn_rt_direct_se", "local_mod", 16, None),
        ("qcn_rt_adaptive_k", "qcn_rt_adaptive_k", "none", 16, None),
    ]
    arch_results = {}
    for tag, arch, se_mode, K, ckpt in configs:
        res = train_and_eval_arch(
            arch,
            train_ex,
            test_ex,
            dev,
            se_mode=se_mode,
            K=K,
            epochs=24,
            seed=16605,
            save_name=ckpt,
        )
        arch_results[tag] = res
        print(
            f"ARCH {tag:22s} | params={res['params']:7d} val_mse={res['val_mse']:.4f} pol_ce={res['pol_ce']:.3f} "
            f"forced_err={res['forced_move_err']:.3f} q_p95={res['q_abs_p95']:.4f} rank={res['capsule_eff_rank']:.2f} "
            f"n225_ms={res['n225_bs32_latency_ms']:.2f}",
            flush=True,
        )

    # 4. Capsule K sweep (K in {4, 8, 16, 32}) on qcn_rt_global vs qcn_rt_direct (§13)
    k_sweep = {}
    for K in (4, 8, 16, 32):
        r_g = train_and_eval_arch(
            "qcn_rt_global", train_ex, test_ex, dev, K=K, epochs=16, seed=16605 + K
        )
        r_d = train_and_eval_arch(
            "qcn_rt_direct", train_ex, test_ex, dev, K=K, epochs=16, seed=16605 + K
        )
        k_sweep[f"K{K}"] = dict(global_only=r_g, direct_readout=r_d)

    # 5. Single-family vs shared-weight check on 3 representative families (othello6, gomoku7, go9_cn)
    single_family_check = {}
    for lane in ("othello6", "gomoku7", "go9_cn"):
        tr_l = [e for e in train_ex if e["lane"] == lane]
        te_l = [e for e in test_ex if e["lane"] == lane]
        r_res = train_and_eval_arch(
            "resnet_se",
            tr_l,
            te_l,
            dev,
            epochs=22,
            seed=16650,
            save_name=f"resnet_se_{lane}.pt",
        )
        r_qcn = train_and_eval_arch(
            "qcn_rt_direct_se",
            tr_l,
            te_l,
            dev,
            se_mode="channel",
            epochs=22,
            seed=16650,
            save_name=f"qcn_rt_direct_se_{lane}.pt",
        )
        single_family_check[lane] = dict(resnet_se=r_res, qcn_rt_direct_se=r_qcn)

    t_gpu1.record()
    torch.cuda.synchronize(dev)
    gpu_s = float(t_gpu0.elapsed_time(t_gpu1) / 1000.0)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (time.process_time() + ru1.ru_utime + ru1.ru_stime) - c0
    wall_s = time.perf_counter() - w0

    g_res = arch_results["qcn_rt_global"]
    d_res = arch_results["qcn_rt_direct"]
    se_res = arch_results["qcn_rt_direct_se_ch"]
    tr_res = arch_results["token_transformer"]

    p95_rel_red = (g_res["q_abs_p95"] - d_res["q_abs_p95"]) / max(
        g_res["q_abs_p95"], 1e-9
    )
    forced_rel_red = (g_res["forced_move_err"] - d_res["forced_move_err"]) / max(
        g_res["forced_move_err"], 1e-9
    )
    rank_drop = (d_res["capsule_eff_rank"] - se_res["capsule_eff_rank"]) / max(
        d_res["capsule_eff_rank"], 1e-9
    )

    p6_held = bool(equiv["pass_"])
    p7_held = bool(p95_rel_red >= 0.15 and forced_rel_red >= 0.15)
    p8_held = bool(
        d_res["n225_bs32_latency_ms"] < tr_res["n225_bs32_latency_ms"]
        and rank_drop <= 0.10
        and (
            se_res["pol_ce"] <= d_res["pol_ce"] + 0.05
            or se_res["val_mse"] <= d_res["val_mse"] + 0.01
        )
    )

    summary = dict(
        schema="origin166_exp_c_gpu_arch/v1",
        i9_zero_teacher=True,
        dataset=dict(lanes=len(raw_by_lane), train=len(train_ex), test=len(test_ex)),
        equivariance_7fam=equiv,
        architectures_shared7=arch_results,
        capsule_k_sweep=k_sweep,
        single_family_comparison=single_family_check,
        diagnostics=dict(
            direct_vs_global_p95_rel_reduction=p95_rel_red,
            direct_vs_global_forced_err_rel_reduction=forced_rel_red,
            se_vs_direct_rank_drop_frac=rank_drop,
            n225_speedup_qcn_over_dense_transformer=tr_res["n225_bs32_latency_ms"]
            / max(d_res["n225_bs32_latency_ms"], 1e-6),
        ),
        p6_held=p6_held,
        p7_held=p7_held,
        p8_held=p8_held,
        science_gpu_seconds=gpu_s,
        science_host_cpu_seconds=cpu_s,
        wall_seconds=wall_s,
    )
    (OUT / "GPU_ARCH166.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXP_C_DONE",
        json.dumps(
            dict(
                p6=p6_held,
                p7=p7_held,
                p8=p8_held,
                p95_red=round(p95_rel_red, 4),
                forced_red=round(forced_rel_red, 4),
                gpu_s=round(gpu_s, 2),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
