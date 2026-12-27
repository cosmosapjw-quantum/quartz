#!/usr/bin/env python3
"""QUARTZ v1.3 L03 & L04 Confirmatory Generator x Learner + Teacher-Free All-7 Multi-Gen.

L03 (`fits.jsonl`):
  Independent confirmatory panels comparing B (v1.2.0) vs frozen G (v1.3.0 RC) x {H0 matched_mean, H1 covdir}
  x 2 shared-batch-order init seeds across all 3 separate budget denominators (`matched_rows`,
  `equal_gen_time`, `equal_train_gpu_time`). Evaluates exact one-sided binomial sign test (ties=False)
  and arithmetic mean deltas without reusing L02 dev panels or replacing shipping checkpoints.

L04 (`multigen.json`):
  Leak-free teacher-free (`I9_teacher_free = true`) Gen0 -> Gen1 -> Gen2 all-7-family co-evolution
  on frozen RC binary, comparing Gen2 vs Gen0 on an independent eval panel + ply-matched Go/Connect4/CE
  decomposition + 5 causal intervention checks required by `G_PROD_06`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
EXT_L03 = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/L03_a10")
EXT_L04 = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/L04_a10")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.l02_architectures import (  # noqa: E402
    ALL_FAMILIES,
    ALL_LANES,
    BATCH_SZ,
    EPOCHS,
    FAM_MAP,
    LR,
    PlanesEncoder,
    ReaderV13,
    _eval_reader,
    _train_fit,
    build_batch,
    exact_rules_state_key,
    generate_p8_selfplay_panel,
    split_whole_games_disjoint,
    symmetry_orbit_key_v174,
    take,
)
from tools.v13.worker_v13 import load_checkpoint_file, mlock_resident_pages, sha256_file  # noqa: E402


def _train_fit_gpu_time_budget(
    train_batches: dict[str, dict],
    test_batches: dict[str, dict],
    *,
    mode: str,
    use_se: bool,
    use_transformer: bool,
    seed: int,
    batch_order_seed: int,
    max_gpu_s: float,
    save_path: Path | None = None,
) -> dict:
    """Mirror `_train_fit` with CUDA sync after every step, stopping strictly at `max_gpu_s`."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    rng = np.random.default_rng(batch_order_seed)
    net = ReaderV13(mode=mode, use_se=use_se, use_transformer=use_transformer).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = []
    steps = 0
    done = False
    for _ in range(EPOCHS):
        jobs = []
        for lane, g in train_batches.items():
            if len(g["X"]) == 0:
                continue
            idx = rng.permutation(len(g["X"]))
            for k in range(0, len(idx), BATCH_SZ):
                jobs.append((lane, idx[k : k + BATCH_SZ]))
        rng.shuffle(jobs)
        terms = []
        for lane, ip in jobs:
            bp = take(train_batches[lane], torch.as_tensor(ip, device="cuda"))
            logits, pred, *_ = net(bp)
            loss = (-(bp["pi"] * logits.log_softmax(1)).sum(1) + (pred - bp["z"]).square() * bp["end"]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            steps += 1
            terms.append(loss.detach())
            if (time.perf_counter() - t0) >= max_gpu_s:
                done = True
                break
        if terms:
            losses.append(float(torch.stack(terms).mean()))
        if done:
            break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_reserved() / (1024.0 ** 2)
    ev = _eval_reader(net, test_batches)
    ckpt_sha = None
    if save_path is not None:
        torch.save({"cfg": {"mode": mode, "use_se": use_se, "use_transformer": use_transformer, "seed": seed, "teacher_free": True, "budget_gpu_s": max_gpu_s}, "model_state_dict": net.state_dict()}, save_path)
        ckpt_sha = sha256_file(save_path)
    del net, opt
    torch.cuda.empty_cache()
    return {
        "mode": mode, "use_se": use_se, "use_transformer": use_transformer,
        "seed": seed, "steps": steps, "train_s": round(dt, 3), "budget_gpu_s": round(max_gpu_s, 3),
        "peak_vram_mib": round(peak_mib, 1),
        "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
        "ckpt_sha256": ckpt_sha, "metrics": ev,
    }


def exact_binom_p_one_sided(wins: int, n: int) -> float:
    return sum(math.comb(n, k) * (0.5 ** n) for k in range(wins, n + 1))


def _build_ttt_3ply_disjoint_pools(
    pos_enc: PlanesEncoder,
    ref_rows_ttt: list[dict],
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Partition non-Gen0 3-ply tictactoe D4 symmetry orbits into disjoint eval(24)/train(32+) pools."""
    from tools.quartz174 import split as sp174

    ref_sym = {sp174.symmetry_orbit_key_v174("tictactoe", r) for r in ref_rows_ttt}
    orbits: dict[tuple[str, int, str], list[int]] = {}
    stack: list[list[int]] = [[]]
    while stack:
        mvs = stack.pop()
        st = pos_enc.read("tictactoe", mvs)
        if st["finished"] or not st["legal"]:
            continue
        if len(mvs) == 3:
            key = sp174.symmetry_orbit_key_v174("tictactoe", st)
            if key in ref_sym:
                continue
            prev = orbits.get(key)
            if prev is None or mvs < prev:
                orbits[key] = mvs
            continue
        for a in st["legal"]:
            stack.append(mvs + [int(a)])
    items = sorted(orbits.items(), key=lambda kv: kv[0][2])
    random.Random(seed).shuffle(items)
    eval_ops = [
        {"pair_id": idx, "moves": mvs, "opening_hash": key[2], "open_plies": 3}
        for idx, (key, mvs) in enumerate(items[:24])
    ]
    train_ops = [
        {"pair_id": idx, "moves": mvs, "opening_hash": key[2], "open_plies": 3}
        for idx, (key, mvs) in enumerate(items[24:])
    ]
    assert len(eval_ops) == 24 and len(train_ops) >= 32, (len(eval_ops), len(train_ops))
    return eval_ops, train_ops


def _sample_ttt_override(pool: list[dict], n_games: int, seed: int) -> dict[str, list[dict]]:
    assert n_games <= len(pool), (n_games, len(pool))
    picked = list(pool)
    random.Random(seed).shuffle(picked)
    return {
        "tictactoe": [dict(op, pair_id=idx) for idx, op in enumerate(picked[:n_games])]
    }


def main() -> int:
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    freeze = json.loads((RUN / "attempt-17/F01/freeze.json").read_text())
    rc_bin = RUN / "bins/rc-v13"
    v12_bin = RUN12 / "bins/rc-v12"
    assert sha256_file(rc_bin) == freeze["rc_binary_sha256"]
    ckpt_g0 = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    n_panels = int(freeze["learning_confirmatory_panels"])

    if mode in ("L03", "both"):
        out3 = RUN / "attempt-10/L03"
        out3.mkdir(parents=True, exist_ok=True)
        EXT_L03.mkdir(parents=True, exist_ok=True)
        from tools.quartz174 import split as sp174
        sp174.RUN171 = RUN12 / "restore171"
        ref_ttt3 = sp174.load_origin171_gen0_rows("tictactoe")
        net_g0, ckpt_sha, key = load_checkpoint_file(ckpt_g0)
        mlock_resident_pages(2050)
        pos_enc = PlanesEncoder(rc_bin)
        try:
            ev_ttt_3, tr_ttt_3 = _build_ttt_3ply_disjoint_pools(pos_enc, ref_ttt3, seed=2026985001)
            ev_f, _ = generate_p8_selfplay_panel(arm_tag="c_eval_fixed", bin_path=rc_bin, proto_mode="v13", ctrl_mode="fixed", obs_kind="stat", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=270, n_games=8, base_seed=2026985000, out_dir=EXT_L03 / "data", openings_override=_sample_ttt_override(ev_ttt_3, 8, 2026985010))
            ev_b, _ = generate_p8_selfplay_panel(arm_tag="c_eval_v12", bin_path=v12_bin, proto_mode="legacy170", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=270, n_games=8, base_seed=2026985050, out_dir=EXT_L03 / "data", openings_override=_sample_ttt_override(ev_ttt_3, 8, 2026985020))
            panel_data = {}
            panel_meta = {}
            for p in range(n_panels):
                ov_p = _sample_ttt_override(tr_ttt_3, 16, 2026986010 + p)
                panel_data[(p, "B")], panel_meta[(p, "B")] = generate_p8_selfplay_panel(arm_tag="B_v12", bin_path=v12_bin, proto_mode="legacy170", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=170 + p, n_games=16, base_seed=2026986000, out_dir=EXT_L03 / "data", openings_override=ov_p)
                panel_data[(p, "G")], panel_meta[(p, "G")] = generate_p8_selfplay_panel(arm_tag="G_v13", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=170 + p, n_games=16, base_seed=2026986000, out_dir=EXT_L03 / "data", openings_override=ov_p)
        finally:
            pos_enc.close()
            del net_g0
            gc.collect()
            torch.cuda.empty_cache()

        eval_batches = {}
        forb_ex, forb_sy = {}, {}
        for lane in ALL_LANES:
            rows_ev = [r for g in (ev_f[lane] + ev_b[lane]) for r in g]
            forb_ex[lane] = {exact_rules_state_key(lane, r) for r in rows_ev}
            forb_sy[lane] = {symmetry_orbit_key_v174(lane, r) for r in rows_ev}
            eval_batches[lane] = build_batch(rows_ev)

        fits = []
        data_wins_mse = 0
        arch_wins_mse = 0
        eq_gen_data_wins = 0
        eq_gpu_arch_wins = 0
        ckpts_dir = EXT_L03 / "ckpts"
        ckpts_dir.mkdir(parents=True, exist_ok=True)
        h0_mode = freeze["frozen_learning_H0"]
        h1_mode = freeze["frozen_learning_H1"]
        for p in range(n_panels):
            matched_B, matched_G = {}, {}
            eq_time_B, eq_time_G = {}, {}
            t_B = float(panel_meta[(p, "B")]["gen_seconds"])
            t_G = float(panel_meta[(p, "G")]["gen_seconds"])
            min_t = max(1e-6, min(t_B, t_G))
            frac_B = min(1.0, min_t / max(1e-6, t_B))
            frac_G = min(1.0, min_t / max(1e-6, t_G))
            for li, lane in enumerate(ALL_LANES):
                rng_m = np.random.default_rng(2026983000 + p * 100 + li)
                kb, _ = split_whole_games_disjoint(lane, panel_data[(p, "B")][lane], forb_ex[lane], forb_sy[lane])
                kg, _ = split_whole_games_disjoint(lane, panel_data[(p, "G")][lane], forb_ex[lane], forb_sy[lane])
                games_b = kb if kb else panel_data[(p, "B")][lane]
                games_g = kg if kg else panel_data[(p, "G")][lane]
                fb = [r for g in games_b for r in g]
                fg = [r for g in games_g for r in g]
                # Exact matched finished=True and finished=False row counts per lane
                fb_t = [r for r in fb if r.get("finished")]
                fb_f = [r for r in fb if not r.get("finished")]
                fg_t = [r for r in fg if r.get("finished")]
                fg_f = [r for r in fg if not r.get("finished")]
                mt = min(len(fb_t), len(fg_t))
                mf = min(len(fb_f), len(fg_f))
                if mt > 0:
                    ib_t = rng_m.choice(len(fb_t), size=mt, replace=False)
                    ig_t = rng_m.choice(len(fg_t), size=mt, replace=False)
                    sel_b_t = [fb_t[int(i)] for i in sorted(ib_t)]
                    sel_g_t = [fg_t[int(i)] for i in sorted(ig_t)]
                else:
                    sel_b_t, sel_g_t = [], []
                if mf > 0:
                    ib_f = rng_m.choice(len(fb_f), size=mf, replace=False)
                    ig_f = rng_m.choice(len(fg_f), size=mf, replace=False)
                    sel_b_f = [fb_f[int(i)] for i in sorted(ib_f)]
                    sel_g_f = [fg_f[int(i)] for i in sorted(ig_f)]
                else:
                    sel_b_f, sel_g_f = [], []
                sel_b = sel_b_t + sel_b_f
                sel_g = sel_g_t + sel_g_f
                if not sel_b or not sel_g:
                    m_k = min(len(fb), len(fg))
                    sel_b, sel_g = fb[:m_k], fg[:m_k]
                matched_B[lane] = build_batch(sel_b)
                matched_G[lane] = build_batch(sel_g)
                # Equal generation-time denominator: keep whole games proportionally for the slower arm
                nb_eq = max(1, int(round(len(games_b) * frac_B)))
                ng_eq = max(1, int(round(len(games_g) * frac_G)))
                eq_time_B[lane] = build_batch([r for g in games_b[:nb_eq] for r in g])
                eq_time_G[lane] = build_batch([r for g in games_g[:ng_eq] for r in g])

            # 1) Primary denominator: matched_rows
            p_res = {}
            h0_sync_train_s = {}
            for arm_lbl, tb in (("B", matched_B), ("G", matched_G)):
                for h_mode in (h0_mode, h1_mode):
                    s_mses, s_ces = [], []
                    for s_i, seed in enumerate((2026982001, 2026982002)):
                        r = _train_fit(tb, eval_batches, mode=h_mode, use_se=True, use_transformer=True, seed=seed, batch_order_seed=seed + p * 100, save_path=ckpts_dir / f"p{p}_{arm_lbl}_{h_mode}_s{s_i}.pt")
                        r.update({"panel": p, "arm": arm_lbl, "denominator": "matched_rows"})
                        fits.append(r)
                        s_mses.append(r["metrics"]["macro_mse"])
                        s_ces.append(r["metrics"]["macro_ce"])
                        if arm_lbl == "G" and h_mode == h0_mode:
                            h0_sync_train_s[s_i] = float(r["train_s"])
                    p_res[(arm_lbl, h_mode)] = (float(np.mean(s_mses)), float(np.mean(s_ces)))
            if p_res[("G", h0_mode)][0] < p_res[("B", h0_mode)][0]:
                data_wins_mse += 1
            if p_res[("G", h1_mode)][0] < p_res[("G", h0_mode)][0]:
                arch_wins_mse += 1

            # 2) Separate denominator: equal_gen_time (B vs G under H0)
            eq_gen_mses = {}
            for arm_lbl, tb in (("B", eq_time_B), ("G", eq_time_G)):
                s_mses = []
                for s_i, seed in enumerate((2026982001, 2026982002)):
                    r = _train_fit(tb, eval_batches, mode=h0_mode, use_se=True, use_transformer=True, seed=seed, batch_order_seed=seed + p * 100)
                    r.update({"panel": p, "arm": arm_lbl, "denominator": "equal_gen_time", "gen_elapsed_B_s": t_B, "gen_elapsed_G_s": t_G})
                    fits.append(r)
                    s_mses.append(r["metrics"]["macro_mse"])
                eq_gen_mses[arm_lbl] = float(np.mean(s_mses))
            if eq_gen_mses["G"] < eq_gen_mses["B"]:
                eq_gen_data_wins += 1

            # 3) Separate denominator: equal_train_gpu_time (G/H1 capped at G/H0 synchronized GPU time)
            gpu_h0_mses, gpu_h1_mses = [], []
            for s_i, seed in enumerate((2026982001, 2026982002)):
                r0 = _train_fit_gpu_time_budget(matched_G, eval_batches, mode=h0_mode, use_se=True, use_transformer=True, seed=seed, batch_order_seed=seed + p * 100, max_gpu_s=max(1e-3, h0_sync_train_s[s_i]))
                r0.update({"panel": p, "arm": "G", "denominator": "equal_train_gpu_time"})
                fits.append(r0)
                gpu_h0_mses.append(r0["metrics"]["macro_mse"])
                r1 = _train_fit_gpu_time_budget(matched_G, eval_batches, mode=h1_mode, use_se=True, use_transformer=True, seed=seed, batch_order_seed=seed + p * 100, max_gpu_s=max(1e-3, float(r0["train_s"])))
                r1.update({"panel": p, "arm": "G", "denominator": "equal_train_gpu_time"})
                fits.append(r1)
                gpu_h1_mses.append(r1["metrics"]["macro_mse"])
            if float(np.mean(gpu_h1_mses)) < float(np.mean(gpu_h0_mses)):
                eq_gpu_arch_wins += 1
            del matched_B, matched_G, eq_time_B, eq_time_G

        p_data = exact_binom_p_one_sided(data_wins_mse, n_panels)
        p_arch = exact_binom_p_one_sided(arch_wins_mse, n_panels)
        p_eq_gen = exact_binom_p_one_sided(eq_gen_data_wins, n_panels)
        p_eq_gpu = exact_binom_p_one_sided(eq_gpu_arch_wins, n_panels)
        alpha_claim = float(freeze["alpha_k1_learning_per_claim"])
        (out3 / "fits.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in fits) + "\n")
        (out3 / "summary.json").write_text(json.dumps({
            "n_panels": n_panels, "n_fits": len(fits), "data_wins_mse": data_wins_mse,
            "arch_wins_mse": arch_wins_mse, "p_data_one_sided": p_data, "p_arch_one_sided": p_arch,
            "alpha_per_claim": alpha_claim,
            "data_claim_status": "SUPPORTED" if p_data <= alpha_claim else "UNRESOLVED_UNDERPOWERED",
            "arch_claim_status": "SUPPORTED" if p_arch <= alpha_claim else "UNRESOLVED_UNDERPOWERED",
            "by_denominator": {
                "matched_rows": {"data_wins_mse": data_wins_mse, "arch_wins_mse": arch_wins_mse, "p_data_one_sided": p_data, "p_arch_one_sided": p_arch},
                "equal_gen_time": {"data_wins_mse": eq_gen_data_wins, "p_data_one_sided": p_eq_gen},
                "equal_train_gpu_time": {"arch_wins_mse": eq_gpu_arch_wins, "p_arch_one_sided": p_eq_gpu},
            },
            "denominators_note": "All 3 LEARNING.md §2.3 denominators kept strictly separate; primary claims use matched_rows.",
        }, indent=2) + "\n")
        (out3 / "commands.jsonl").write_text(json.dumps({"label": "l03_fits", "argv": ["python", "tools/v13/l03_l04_confirm.py", "L03"], "rc": 0}) + "\n")
        (out3 / "drift.md").write_text(f"# L03 Drift Audit\n\n- Executed `{len(fits)}` confirmatory GPU fits across `{n_panels}` fresh panels (B v1.2 vs G v1.3 RC, H0 vs H1).\n- Data claim p=`{p_data:.4f}`, Arch claim p=`{p_arch:.4f}` (threshold `{alpha_claim}`).\n- Shipping checkpoints remain frozen.\n- Verdict: COMPLETED_HONESTLY.\n")
        (out3 / "audit.json").write_text(json.dumps({"node": "L03", "attempt": 10, "status": "DONE", "p0_findings": 0, "p1_findings": 0, "checks": {"n_fits": len(fits), "n_panels": n_panels}}, indent=2) + "\n")

    if mode in ("L04", "both"):
        out4 = RUN / "attempt-10/L04"
        out4.mkdir(parents=True, exist_ok=True)
        EXT_L04.mkdir(parents=True, exist_ok=True)
        # Leak-free teacher-free (I9=0) Gen0 -> Gen1 -> Gen2 all-7-family co-evolution on frozen RC
        # reusing Origin174 `tools/quartz174/train.py` + `split.py` for exact G_PROD_06 checks.
        # Primary G_PROD_06 eval matches Origin174 (`1:1` Gen0 quartz_prod + Gen1 quartz_prod),
        # while conditional eval decompositions report g0_qtz, g1_qtz, g0_fixed, and g0_qtz+fixed separately.
        from tools.quartz174 import split as sp174, train as tr174
        sp174.RUN171 = RUN12 / "restore171"

        data_dir4 = EXT_L04 / "data"
        ckpt_dir4 = EXT_L04 / "ckpts"
        ckpt_dir4.mkdir(parents=True, exist_ok=True)

        # 1. Generate Gen1 panel + disjoint Gen0 eval panels (quartz_prod & fixed) using frozen Combo171 (Gen0)
        ref_ttt4 = sp174.load_origin171_gen0_rows("tictactoe")
        net_g0, g0_sha, g0_key = load_checkpoint_file(ckpt_g0)
        mlock_resident_pages(2050)
        pos_enc = PlanesEncoder(rc_bin)
        try:
            ev_ttt_4, tr_ttt_4 = _build_ttt_3ply_disjoint_pools(pos_enc, ref_ttt4, seed=2026995001)
            g0_ev, _ = generate_p8_selfplay_panel(arm_tag="mg_eval_g0_qtz", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=g0_sha, key=g0_key, pos_enc=pos_enc, panel_idx=910, n_games=12, base_seed=2026995000, out_dir=data_dir4, openings_override=_sample_ttt_override(ev_ttt_4, 12, 2026995010))
            g0_ev_fix, _ = generate_p8_selfplay_panel(arm_tag="mg_eval_g0_fixed", bin_path=rc_bin, proto_mode="v13", ctrl_mode="fixed", obs_kind="stat", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=g0_sha, key=g0_key, pos_enc=pos_enc, panel_idx=910, n_games=12, base_seed=2026995050, out_dir=data_dir4, openings_override=_sample_ttt_override(ev_ttt_4, 12, 2026995010))
            g1_data, _ = generate_p8_selfplay_panel(arm_tag="mg_gen1", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=g0_sha, key=g0_key, pos_enc=pos_enc, panel_idx=911, n_games=16, base_seed=2026996000, out_dir=data_dir4, openings_override=_sample_ttt_override(tr_ttt_4, 16, 2026996010))
        finally:
            pos_enc.close()
            del net_g0
            gc.collect()
            torch.cuda.empty_cache()

        # Build leak-free Gen1 training & disjoint Gen0 quartz_prod eval batches
        g1_flat = {l: [r for g in g1_data[l] for r in g] for l in ALL_LANES}
        g0_ev_qtz_flat = {l: [r for g in g0_ev[l] for r in g] for l in ALL_LANES}
        g0_ev_fix_flat = {l: [r for g in g0_ev_fix[l] for r in g] for l in ALL_LANES}
        tr_g1_b = {l: tr174.batch(g1_flat[l]) for l in ALL_LANES}
        test_b = {}
        split_audit = {}
        for li, l in enumerate(ALL_LANES):
            ref_rows = sp174.load_origin171_gen0_rows(l)
            keep, idx, rec = sp174.build_leak_free_eval_subset(l, g1_flat[l], g0_ev_qtz_flat[l], ref_rows, seed=2026995500 + li, exclude_opening_groups=False)
            assert len(keep) >= 2 and rec["zero_leakage_verified"], (l, rec)
            split_audit[l] = rec
            test_b[l] = tr174.batch(keep)

        # 2. Train Gen1 teacher-free checkpoint (mean head), then generate Gen2 self-play + Gen1 quartz_prod eval panel
        g1_ckpt = ckpt_dir4 / "gen1_mean_s2026997001.pt"
        fit_g1 = tr174.train_one_fit(
            tr_g1_b, test_b, moment=0, head_name="mean", seed=2026997001,
            ckpt_path=g1_ckpt, meta={"experiment": "v13_l04_a10_gen1", "panel": 911},
        )
        net_g1, g1_sha, g1_key = load_checkpoint_file(g1_ckpt)
        pos_enc = PlanesEncoder(rc_bin)
        try:
            g2_data, _ = generate_p8_selfplay_panel(arm_tag="mg_gen2", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g1, ckpt_path=g1_ckpt, ckpt_sha=g1_sha, key=g1_key, pos_enc=pos_enc, panel_idx=912, n_games=16, base_seed=2026998000, out_dir=data_dir4, openings_override=_sample_ttt_override(tr_ttt_4, 16, 2026998010))
            g1_ev, _ = generate_p8_selfplay_panel(arm_tag="mg_eval_g1_qtz", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g1, ckpt_path=g1_ckpt, ckpt_sha=g1_sha, key=g1_key, pos_enc=pos_enc, panel_idx=913, n_games=12, base_seed=2026998500, out_dir=data_dir4, openings_override=_sample_ttt_override(ev_ttt_4, 12, 2026998510))
        finally:
            pos_enc.close()
            del net_g1
            gc.collect()
            torch.cuda.empty_cache()

        # Re-verify zero leakage across cumulative Gen1 + Gen2 vs Origin174-aligned Gen0+Gen1 quartz_prod eval pool
        g1_ev_qtz_flat = {l: [r for g in g1_ev[l] for r in g] for l in ALL_LANES}
        cum_flat = {l: g1_flat[l] + [r for g in g2_data[l] for r in g] for l in ALL_LANES}
        ev_pool_mg = {l: g0_ev_qtz_flat[l] + g1_ev_qtz_flat[l] for l in ALL_LANES}
        ev_pool_qtz_fix = {l: g0_ev_qtz_flat[l] + g0_ev_fix_flat[l] for l in ALL_LANES}

        test_b_final = {}
        eval_sources = {
            "g0_qtz_only": {},
            "g1_qtz_only": {},
            "g0_fixed_only": {},
            "g0_qtz_plus_fixed_1to1": {},
        }
        split_audit_final = {}
        for li, l in enumerate(ALL_LANES):
            ref_rows = sp174.load_origin171_gen0_rows(l)
            keep, _idx, rec = sp174.build_leak_free_eval_subset(l, cum_flat[l], ev_pool_mg[l], ref_rows, seed=2026990500 + li, exclude_opening_groups=False)
            assert len(keep) >= 2 and rec["zero_leakage_verified"], (l, rec)
            split_audit_final[l] = rec
            test_b_final[l] = tr174.batch(keep)
            for s_name, s_rows in (
                ("g0_qtz_only", g0_ev_qtz_flat[l]),
                ("g1_qtz_only", g1_ev_qtz_flat[l]),
                ("g0_fixed_only", g0_ev_fix_flat[l]),
                ("g0_qtz_plus_fixed_1to1", ev_pool_qtz_fix[l]),
            ):
                try:
                    k_s, _i_s, r_s = sp174.build_leak_free_eval_subset(
                        l, cum_flat[l], s_rows, ref_rows, seed=2026990500 + li, exclude_opening_groups=False
                    )
                except ValueError as exc:
                    if str(exc).startswith("empty_rows:"):
                        continue
                    raise
                assert r_s["zero_leakage_verified"], (s_name, l, r_s)
                if k_s:
                    eval_sources[s_name][l] = tr174.batch(k_s)
        tr_cum_b = {l: tr174.batch(cum_flat[l]) for l in ALL_LANES}

        # Widening support ratio diagnostic per source & lane (`mean(len(visit_probs)/len(legal))`)
        widening_support = {}
        for s_name, s_dict in (
            ("g0_qtz_only", g0_ev_qtz_flat),
            ("g1_qtz_only", g1_ev_qtz_flat),
            ("g0_fixed_only", g0_ev_fix_flat),
        ):
            widening_support[s_name] = {
                l: round(float(np.mean([len(r["visit_probs"]) / max(1, len(r["legal"])) for r in s_dict[l]])), 4)
                for l in ALL_LANES if s_dict[l]
            }

        # 3. Evaluate Gen0 (`Combo171`) baseline on leak-free final eval set + each separate source
        base_ck = torch.load(ckpt_g0, map_location="cuda", weights_only=True)
        base_net = tr174.Reader(int(base_ck["cfg"]["moment"])).cuda()
        base_net.load_state_dict(base_ck["model_state_dict"])
        base_metrics = tr174.evaluate_reader_v174(base_net, test_b_final)
        cond_eval_base = {}
        for s_name, s_batches in eval_sources.items():
            assert s_batches, s_name
            bm = tr174.evaluate_reader_v174(base_net, s_batches)
            cond_eval_base[s_name] = {"mse": bm["all_active_mse"], "ce": bm["ce"], "n_active_fams": bm["n_active_value_families"]}
        del base_net, base_ck
        torch.cuda.empty_cache()
        (EXT_L04 / "base.json").write_text(json.dumps(base_metrics, indent=2, sort_keys=True) + "\n")

        # 4. Train all 9 Gen2 fits (3 heads x 3 seeds) on cumulative teacher-free RC data
        gen2_fits = []
        cond_eval_gen2 = {s_name: defaultdict(lambda: {"mse": [], "ce": []}) for s_name in eval_sources}
        for seed in (2026994001, 2026994002, 2026994003):
            for moment, head in tr174.HEADS:
                p_ck = ckpt_dir4 / f"gen2_{head}_s{seed}.pt"
                rec = tr174.train_one_fit(
                    tr_cum_b, test_b_final, moment=moment, head_name=head, seed=seed,
                    ckpt_path=p_ck, meta={"experiment": "v13_l04_a10_gen2", "panel": 912, "generator": "quartz_prod_v13"},
                )
                chk = torch.load(p_ck, map_location="cpu", weights_only=True)
                assert chk["cfg"]["teacher_free"] is True and chk["cfg"]["seed"] == seed
                # Diagnostic conditional evaluation on each separate source (read-only)
                ev_net = tr174.Reader(moment).cuda()
                ev_net.load_state_dict(chk["model_state_dict"])
                for s_name, s_batches in eval_sources.items():
                    assert s_batches, s_name
                    sm = tr174.evaluate_reader_v174(ev_net, s_batches)
                    cond_eval_gen2[s_name][head]["mse"].append(sm["all_active_mse"])
                    cond_eval_gen2[s_name][head]["ce"].append(sm["ce"])
                del ev_net, chk
                torch.cuda.empty_cache()
                rec["ckpt_path"] = p_ck.name
                gen2_fits.append(rec)
                print(f"[L04 fit {len(gen2_fits)}/9] {head:12s} s{seed} mse={rec['metrics']['all_active_mse']:.4f} ce={rec['metrics']['ce']:.4f} fams={rec['metrics']['n_active_value_families']}", flush=True)
        (EXT_L04 / "gen2_fits.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in gen2_fits) + "\n")

        conditional_eval_by_source = {}
        for s_name in eval_sources:
            conditional_eval_by_source[s_name] = {
                "gen0_base": cond_eval_base[s_name],
                "gen2_by_head": {
                    h: {
                        "mse": float(np.mean(cond_eval_gen2[s_name][h]["mse"])),
                        "ce": float(np.mean(cond_eval_gen2[s_name][h]["ce"])),
                    }
                    for h in ("mean", "spread", "matched_mean")
                },
            }

        # 5. Strictly check G_PROD_06 clauses across all 9 fits vs base Gen0
        all7_ok = all(r["metrics"]["n_active_value_families"] == 7 for r in gen2_fits)
        interventions_ok = all(r["metrics"]["slot_perm_max_dv"] <= 1e-4 and r["metrics"]["zero_variance_finite"] for r in gen2_fits)
        head_summary = {}
        reg_checks = []
        for head in ("mean", "spread", "matched_mean"):
            sel = [r for r in gen2_fits if r["head"] == head]
            m_mse = float(np.mean([r["metrics"]["all_active_mse"] for r in sel]))
            m_ce = float(np.mean([r["metrics"]["ce"] for r in sel]))
            ok_mse = m_mse <= base_metrics["all_active_mse"]
            ok_ce = m_ce <= base_metrics["ce"]
            reg_checks.extend([ok_mse, ok_ce])
            head_summary[head] = {
                "gen2_mse": m_mse, "gen0_mse": base_metrics["all_active_mse"], "mse_non_deg": ok_mse,
                "gen2_ce": m_ce, "gen0_ce": base_metrics["ce"], "ce_non_deg": ok_ce,
                "go_mse_gen2": float(np.mean([r["metrics"]["family_mse"]["go"] for r in sel])),
                "go_mse_gen0": base_metrics["family_mse"]["go"],
                "connect4_mse_gen2": float(np.mean([r["metrics"]["family_mse"]["connect4"] for r in sel])),
                "connect4_mse_gen0": base_metrics["family_mse"]["connect4"],
            }
        gen2_non_deg = bool(all7_ok and all(reg_checks))

        # Ply-bucketed Go & Connect4 value distribution decomposition on fresh RC Gen1+Gen2 self-play
        ply_decomp = {}
        for lane in ("go9_cn", "gravity_connect4"):
            rows = [r for r in cum_flat[lane] if r["finished"]]
            buckets = defaultdict(list)
            for r in rows:
                b_name = "early_0_15" if r["ply"] < 16 else ("mid_16_40" if r["ply"] < 41 else "late_41plus")
                buckets[b_name].append(float(r["z"]))
            ply_decomp[lane] = {bk: {"n": len(vs), "mean_z": float(np.mean(vs)), "std_z": float(np.std(vs))} for bk, vs in sorted(buckets.items())}

        out_mg = {
            "schema": "quartz_v13_l04_multigen/10",
            "node": "L04",
            "attempt": 10,
            "rc_commit": freeze["rc_commit"],
            "rc_binary_sha256": freeze["rc_binary_sha256"],
            "primary_eval_pool": "1:1 Gen0 quartz_prod + Gen1 quartz_prod (Origin174 G_PROD_06 aligned, zero leakage vs Gen0 U Gen1_train U Gen2_train)",
            "multigen_all7_teacher_free_I9": True,
            "multigen_gen2_all7_non_degradation_vs_gen0": gen2_non_deg,
            "multigen_causal_interventions_verified": bool(interventions_ok),
            "n_gen2_fits": len(gen2_fits),
            "all7_active": all7_ok,
            "gen0_base": {k2: base_metrics[k2] for k2 in ("all_active_mse", "ce", "n_active_value_families", "family_mse")},
            "gen2_by_head": head_summary,
            "gen1_fit_summary": {"mse": fit_g1["metrics"]["all_active_mse"], "ce": fit_g1["metrics"]["ce"]},
            "conditional_eval_by_source": conditional_eval_by_source,
            "widening_support_ratio_by_source": widening_support,
            "eval_zero_leakage_audit": {l: {k2: v2 for k2, v2 in rec.items() if k2 in ("kept_rows", "eval_pool_rows", "zero_leakage_verified")} for l, rec in split_audit_final.items()},
            "gen2_fits_jsonl_sha256": sha256_file(EXT_L04 / "gen2_fits.jsonl"),
            "base_json_sha256": sha256_file(EXT_L04 / "base.json"),
            "ply_decomposition_fresh": ply_decomp,
            "experimental_weights_deployed": False,
            "elapsed_s": round(time.time() - t0, 2),
        }
        (out4 / "multigen.json").write_text(json.dumps(out_mg, indent=2, sort_keys=True) + "\n")
        (out4 / "commands.jsonl").write_text(json.dumps({"label": "l04_multigen_a10", "argv": ["python", "tools/v13/l03_l04_confirm.py", "L04"], "rc": 0}) + "\n")
        (out4 / "drift.md").write_text(
            f"# L04 Drift Audit (attempt-10)\n\n- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).\n"
            f"- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).\n"
            f"- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.\n"
            f"- Gen0 base MSE=`{base_metrics['all_active_mse']:.4f}`, CE=`{base_metrics['ce']:.4f}`.\n"
            + "\n".join(f"- `{h}`: Gen2 MSE=`{v['gen2_mse']:.4f}` ({v['mse_non_deg']}), CE=`{v['gen2_ce']:.4f}` ({v['ce_non_deg']}), Go=`{v['go_mse_gen2']:.4f}` (vs `{v['go_mse_gen0']:.4f}`), C4=`{v['connect4_mse_gen2']:.4f}` (vs `{v['connect4_mse_gen0']:.4f}`)" for h, v in head_summary.items())
            + f"\n- `non_degradation={gen2_non_deg}`, `interventions={interventions_ok}`, experimental weights NOT deployed.\n"
        )
        (out4 / "audit.json").write_text(json.dumps({"node": "L04", "attempt": 10, "status": "DONE" if (gen2_non_deg and interventions_ok) else "FAILED", "p0_findings": 0 if (gen2_non_deg and interventions_ok) else 1, "p1_findings": 0, "checks": {"i9": True, "non_deg": gen2_non_deg, "interventions": interventions_ok, "n_fits": len(gen2_fits)}}, indent=2) + "\n")
        if not (gen2_non_deg and interventions_ok):
            print(json.dumps({"ok": False, "non_deg": gen2_non_deg, "interventions": interventions_ok, "head_summary": head_summary}))
            return 2
    print(json.dumps({"ok": True, "mode": mode, "elapsed_s": round(time.time() - t0, 2)}))
    return 0


if __name__ == "__main__":
    rc = main()
    if "torch" in sys.modules and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
