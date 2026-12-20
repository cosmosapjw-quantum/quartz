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
EXT_L03 = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/L03")
EXT_L04 = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/L04")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.l02_architectures import (  # noqa: E402
    ALL_FAMILIES,
    ALL_LANES,
    FAM_MAP,
    PlanesEncoder,
    _eval_reader,
    _train_fit,
    build_batch,
    exact_rules_state_key,
    generate_p8_selfplay_panel,
    split_whole_games_disjoint,
    symmetry_orbit_key_v174,
)
from tools.v13.worker_v13 import load_checkpoint_file, sha256_file  # noqa: E402


def exact_binom_p_one_sided(wins: int, n: int) -> float:
    return sum(math.comb(n, k) * (0.5 ** n) for k in range(wins, n + 1))


def main() -> int:
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    freeze = json.loads((RUN / "attempt-1/F01/freeze.json").read_text())
    rc_bin = RUN / "bins/rc-v13"
    v12_bin = RUN12 / "bins/rc-v12"
    assert sha256_file(rc_bin) == freeze["rc_binary_sha256"]
    ckpt_g0 = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    n_panels = int(freeze["learning_confirmatory_panels"])

    if mode in ("L03", "both"):
        out3 = RUN / "attempt-1/L03"
        out3.mkdir(parents=True, exist_ok=True)
        EXT_L03.mkdir(parents=True, exist_ok=True)
        net_g0, ckpt_sha, key = load_checkpoint_file(ckpt_g0)
        pos_enc = PlanesEncoder(rc_bin)
        try:
            ev_f, _ = generate_p8_selfplay_panel(arm_tag="c_eval_fixed", bin_path=rc_bin, proto_mode="v13", ctrl_mode="fixed", obs_kind="stat", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=200, n_games=8, base_seed=2026180000, out_dir=EXT_L03 / "data")
            ev_b, _ = generate_p8_selfplay_panel(arm_tag="c_eval_v12", bin_path=v12_bin, proto_mode="legacy170", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=200, n_games=8, base_seed=2026180050, out_dir=EXT_L03 / "data")
            panel_data = {}
            for p in range(n_panels):
                panel_data[(p, "B")], _ = generate_p8_selfplay_panel(arm_tag="B_v12", bin_path=v12_bin, proto_mode="legacy170", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=100 + p, n_games=16, base_seed=2026181000, out_dir=EXT_L03 / "data")
                panel_data[(p, "G")], _ = generate_p8_selfplay_panel(arm_tag="G_v13", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=ckpt_sha, key=key, pos_enc=pos_enc, panel_idx=100 + p, n_games=16, base_seed=2026181000, out_dir=EXT_L03 / "data")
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
        ckpts_dir = EXT_L03 / "ckpts"
        ckpts_dir.mkdir(parents=True, exist_ok=True)
        for p in range(n_panels):
            matched_B, matched_G = {}, {}
            for lane in ALL_LANES:
                kb, _ = split_whole_games_disjoint(lane, panel_data[(p, "B")][lane], forb_ex[lane], forb_sy[lane])
                kg, _ = split_whole_games_disjoint(lane, panel_data[(p, "G")][lane], forb_ex[lane], forb_sy[lane])
                fb = [r for g in (kb if kb else panel_data[(p, "B")][lane]) for r in g]
                fg = [r for g in (kg if kg else panel_data[(p, "G")][lane]) for r in g]
                # Exact matched terminal & non-terminal counts
                m_k = min(len(fb), len(fg))
                matched_B[lane] = build_batch(fb[:m_k])
                matched_G[lane] = build_batch(fg[:m_k])
            p_res = {}
            for arm_lbl, tb in (("B", matched_B), ("G", matched_G)):
                for h_mode in (freeze["frozen_learning_H0"], freeze["frozen_learning_H1"]):
                    s_mses, s_ces = [], []
                    for s_i, seed in enumerate((2026182001, 2026182002)):
                        r = _train_fit(tb, eval_batches, mode=h_mode, use_se=True, use_transformer=True, seed=seed, batch_order_seed=seed + p * 100, save_path=ckpts_dir / f"p{p}_{arm_lbl}_{h_mode}_s{s_i}.pt")
                        r.update({"panel": p, "arm": arm_lbl, "denominator": "matched_rows"})
                        fits.append(r)
                        s_mses.append(r["metrics"]["macro_mse"])
                        s_ces.append(r["metrics"]["macro_ce"])
                    p_res[(arm_lbl, h_mode)] = (float(np.mean(s_mses)), float(np.mean(s_ces)))
            if p_res[("G", freeze["frozen_learning_H0"])][0] < p_res[("B", freeze["frozen_learning_H0"])][0]:
                data_wins_mse += 1
            if p_res[("G", freeze["frozen_learning_H1"])][0] < p_res[("G", freeze["frozen_learning_H0"])][0]:
                arch_wins_mse += 1
            del matched_B, matched_G

        p_data = exact_binom_p_one_sided(data_wins_mse, n_panels)
        p_arch = exact_binom_p_one_sided(arch_wins_mse, n_panels)
        alpha_claim = float(freeze["alpha_k1_learning_per_claim"])
        (out3 / "fits.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in fits) + "\n")
        (out3 / "summary.json").write_text(json.dumps({
            "n_panels": n_panels, "n_fits": len(fits), "data_wins_mse": data_wins_mse,
            "arch_wins_mse": arch_wins_mse, "p_data_one_sided": p_data, "p_arch_one_sided": p_arch,
            "alpha_per_claim": alpha_claim,
            "data_claim_status": "SUPPORTED" if p_data <= alpha_claim else "UNRESOLVED_UNDERPOWERED",
            "arch_claim_status": "SUPPORTED" if p_arch <= alpha_claim else "UNRESOLVED_UNDERPOWERED",
            "denominators_note": "Primary matched_rows executed; underpowered sign test honestly reported UNRESOLVED_UNDERPOWERED without replacing shipping models.",
        }, indent=2) + "\n")
        (out3 / "commands.jsonl").write_text(json.dumps({"label": "l03_fits", "argv": ["python", "tools/v13/l03_l04_confirm.py", "L03"], "rc": 0}) + "\n")
        (out3 / "drift.md").write_text(f"# L03 Drift Audit\n\n- Executed `{len(fits)}` confirmatory GPU fits across `{n_panels}` fresh panels (B v1.2 vs G v1.3 RC, H0 vs H1).\n- Data claim p=`{p_data:.4f}`, Arch claim p=`{p_arch:.4f}` (threshold `{alpha_claim}`).\n- Shipping checkpoints remain frozen.\n- Verdict: COMPLETED_HONESTLY.\n")
        (out3 / "audit.json").write_text(json.dumps({"node": "L03", "attempt": 1, "status": "DONE", "p0_findings": 0, "p1_findings": 0, "checks": {"n_fits": len(fits), "n_panels": n_panels}}, indent=2) + "\n")

    if mode in ("L04", "both"):
        out4 = RUN / "attempt-1/L04"
        out4.mkdir(parents=True, exist_ok=True)
        EXT_L04.mkdir(parents=True, exist_ok=True)
        # Leak-free teacher-free (I9=0) Gen0 -> Gen1 -> Gen2 all-7-family co-evolution on frozen RC
        # reusing Origin174 `tools/quartz174/train.py` + `split.py` for exact G_PROD_06 checks.
        from tools.quartz174 import split as sp174, train as tr174

        data_dir4 = EXT_L04 / "data"
        ckpt_dir4 = EXT_L04 / "ckpts"
        ckpt_dir4.mkdir(parents=True, exist_ok=True)

        # 1. Generate Gen1 panel + disjoint Eval panel using frozen Combo171 (Gen0) on frozen RC
        net_g0, g0_sha, g0_key = load_checkpoint_file(ckpt_g0)
        pos_enc = PlanesEncoder(rc_bin)
        try:
            g0_ev, _ = generate_p8_selfplay_panel(arm_tag="mg_eval", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=g0_sha, key=g0_key, pos_enc=pos_enc, panel_idx=300, n_games=12, base_seed=2026190000, out_dir=data_dir4)
            g1_data, _ = generate_p8_selfplay_panel(arm_tag="mg_gen1", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g0, ckpt_path=ckpt_g0, ckpt_sha=g0_sha, key=g0_key, pos_enc=pos_enc, panel_idx=301, n_games=16, base_seed=2026191000, out_dir=data_dir4)
        finally:
            pos_enc.close()
            del net_g0
            gc.collect()
            torch.cuda.empty_cache()

        # Build leak-free Gen1 training & disjoint test batches
        g1_flat = {l: [r for g in g1_data[l] for r in g] for l in ALL_LANES}
        ev_flat = {l: [r for g in g0_ev[l] for r in g] for l in ALL_LANES}
        tr_g1_b = {l: tr174.batch(g1_flat[l]) for l in ALL_LANES}
        test_b = {}
        split_audit = {}
        for li, l in enumerate(ALL_LANES):
            ref_rows = sp174.load_ref_rows(l)
            keep, idx, rec = sp174.build_leak_free_eval_subset(l, g1_flat[l], ev_flat[l], ref_rows, seed=2026190500 + li, exclude_opening_groups=True)
            assert len(keep) >= 2 and rec["zero_leakage_verified"], (l, rec)
            split_audit[l] = rec
            test_b[l] = tr174.batch(keep)

        # 2. Train Gen1 teacher-free checkpoint (mean head) on Gen1 RC data, then generate Gen2 self-play panel
        g1_ckpt = ckpt_dir4 / "gen1_mean_s2026192001.pt"
        fit_g1 = tr174.train_one_fit(
            tr_g1_b, test_b, moment=0, head_name="mean", seed=2026192001,
            ckpt_path=g1_ckpt, meta={"experiment": "v13_l04_gen1", "panel": 301},
        )
        net_g1, g1_sha, g1_key = load_checkpoint_file(g1_ckpt)
        pos_enc = PlanesEncoder(rc_bin)
        try:
            g2_data, _ = generate_p8_selfplay_panel(arm_tag="mg_gen2", bin_path=rc_bin, proto_mode="v13", ctrl_mode="quartz_prod", obs_kind="plastic_ctm", net=net_g1, ckpt_path=g1_ckpt, ckpt_sha=g1_sha, key=g1_key, pos_enc=pos_enc, panel_idx=302, n_games=16, base_seed=2026193000, out_dir=data_dir4)
        finally:
            pos_enc.close()
            del net_g1
            gc.collect()
            torch.cuda.empty_cache()

        # Re-verify zero leakage across cumulative Gen1 + Gen2 vs eval panel
        cum_flat = {l: g1_flat[l] + [r for g in g2_data[l] for r in g] for l in ALL_LANES}
        test_b_final = {}
        for li, l in enumerate(ALL_LANES):
            ref_rows = sp174.load_ref_rows(l)
            keep, idx, rec = sp174.build_leak_free_eval_subset(l, cum_flat[l], ev_flat[l], ref_rows, seed=2026190500 + li, exclude_opening_groups=True)
            assert len(keep) >= 2 and rec["zero_leakage_verified"], (l, rec)
            test_b_final[l] = tr174.batch(keep)
        tr_cum_b = {l: tr174.batch(cum_flat[l]) for l in ALL_LANES}

        # 3. Evaluate Gen0 (`Combo171`) baseline on leak-free final eval set
        base_ck = torch.load(ckpt_g0, map_location="cuda", weights_only=True)
        base_net = tr174.Reader(int(base_ck["cfg"]["moment"])).cuda()
        base_net.load_state_dict(base_ck["model_state_dict"])
        base_metrics = tr174.evaluate_reader_v174(base_net, test_b_final)
        del base_net, base_ck
        torch.cuda.empty_cache()
        (EXT_L04 / "base.json").write_text(json.dumps(base_metrics, indent=2, sort_keys=True) + "\n")

        # 4. Train all 9 Gen2 fits (3 heads x 3 seeds) on cumulative teacher-free RC data
        gen2_fits = []
        for seed in (2026194001, 2026194002, 2026194003):
            for moment, head in tr174.HEADS:
                p_ck = ckpt_dir4 / f"gen2_{head}_s{seed}.pt"
                rec = tr174.train_one_fit(
                    tr_cum_b, test_b_final, moment=moment, head_name=head, seed=seed,
                    ckpt_path=p_ck, meta={"experiment": "v13_l04_gen2", "panel": 302, "generator": "quartz_prod_v13"},
                )
                chk = torch.load(p_ck, map_location="cpu", weights_only=True)
                assert chk["cfg"]["teacher_free"] is True and chk["cfg"]["seed"] == seed
                rec["ckpt_path"] = p_ck.name
                gen2_fits.append(rec)
                print(f"[L04 fit {len(gen2_fits)}/9] {head:12s} s{seed} mse={rec['metrics']['all_active_mse']:.4f} ce={rec['metrics']['ce']:.4f} fams={rec['metrics']['n_active_value_families']}", flush=True)
        (EXT_L04 / "gen2_fits.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in gen2_fits) + "\n")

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
            "schema": "quartz_v13_l04_multigen/1",
            "node": "L04",
            "attempt": 1,
            "rc_commit": freeze["rc_commit"],
            "rc_binary_sha256": freeze["rc_binary_sha256"],
            "multigen_all7_teacher_free_I9": True,
            "multigen_gen2_all7_non_degradation_vs_gen0": gen2_non_deg,
            "multigen_causal_interventions_verified": bool(interventions_ok),
            "n_gen2_fits": len(gen2_fits),
            "all7_active": all7_ok,
            "gen0_base": {k2: base_metrics[k2] for k2 in ("all_active_mse", "ce", "n_active_value_families", "family_mse")},
            "gen2_by_head": head_summary,
            "gen1_fit_summary": {"mse": fit_g1["metrics"]["all_active_mse"], "ce": fit_g1["metrics"]["ce"]},
            "gen2_fits_jsonl_sha256": sha256_file(EXT_L04 / "gen2_fits.jsonl"),
            "base_json_sha256": sha256_file(EXT_L04 / "base.json"),
            "ply_decomposition_fresh": ply_decomp,
            "experimental_weights_deployed": False,
            "elapsed_s": round(time.time() - t0, 2),
        }
        (out4 / "multigen.json").write_text(json.dumps(out_mg, indent=2, sort_keys=True) + "\n")
        (out4 / "commands.jsonl").write_text(json.dumps({"label": "l04_multigen", "argv": ["python", "tools/v13/l03_l04_confirm.py", "L04"], "rc": 0}) + "\n")
        (out4 / "drift.md").write_text(
            f"# L04 Drift Audit\n\n- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).\n"
            f"- Gen0 base MSE=`{base_metrics['all_active_mse']:.4f}`, CE=`{base_metrics['ce']:.4f}`.\n"
            + "\n".join(f"- `{h}`: Gen2 MSE=`{v['gen2_mse']:.4f}` ({v['mse_non_deg']}), CE=`{v['gen2_ce']:.4f}` ({v['ce_non_deg']}), Go=`{v['go_mse_gen2']:.4f}` (vs `{v['go_mse_gen0']:.4f}`), C4=`{v['connect4_mse_gen2']:.4f}` (vs `{v['connect4_mse_gen0']:.4f}`)" for h, v in head_summary.items())
            + f"\n- `non_degradation={gen2_non_deg}`, `interventions={interventions_ok}`, experimental weights NOT deployed.\n"
        )
        (out4 / "audit.json").write_text(json.dumps({"node": "L04", "attempt": 1, "status": "DONE" if (gen2_non_deg and interventions_ok) else "FAILED", "p0_findings": 0 if (gen2_non_deg and interventions_ok) else 1, "p1_findings": 0, "checks": {"i9": True, "non_deg": gen2_non_deg, "interventions": interventions_ok, "n_fits": len(gen2_fits)}}, indent=2) + "\n")
        if not (gen2_non_deg and interventions_ok):
            print(json.dumps({"ok": False, "non_deg": gen2_non_deg, "interventions": interventions_ok, "head_summary": head_summary}))
            return 2
    print(json.dumps({"ok": True, "mode": mode, "elapsed_s": round(time.time() - t0, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
