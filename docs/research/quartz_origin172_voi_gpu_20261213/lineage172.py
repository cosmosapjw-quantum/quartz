"""C03: 1,372-lineage clone-invariant action-signature quotient (1,352 Origin171 + 20 Origin171 stages),
symmetric HardBudget(4000 us) exact simple-regret recovery benchmark
(fixed vs signed_switch vs budget_alloc vs budget_alloc_gpu),
and frozen BudgetAllocGpu controller contract."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from collections import Counter
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from common172 import (
    BIN,
    D,
    DOC171,
    FAMILY,
    OLD166,
    PREV168,
    RUN,
    RUN169,
    RUN170,
    digest,
)
import option169 as opt169
import mutation169 as mut169
import mutation170 as mut170

OFFLINE_REPLAY = False


def load_lineage_bank_172():
    rows171 = [
        json.loads(l)
        for l in (DOC171 / "descendants171.jsonl").read_text().splitlines()
        if l.strip()
    ]
    assert len(rows171) == 1352, len(rows171)
    stages171 = re.findall(
        r"^## ([RC]\d\d(?:-fix)?) ", (DOC171 / "LAB.md").read_text(), flags=re.M
    )
    assert len(stages171) == 20, len(stages171)
    total = len(rows171) + len(stages171)
    assert total == 1372
    bank = []
    for r in rows171:
        bank.append(
            {
                "id": r["parent"],
                "operator": r["operator"],
                "prefer": r["queries"][0],
                "old_mass": r["proposal_mass_cost_ledger"]
                * (len(rows171) / float(total)),
                "origin_round": r["origin_round"],
            }
        )
    for i, st in enumerate(stages171):
        bank.append(
            {
                "id": f"171-{st}",
                "operator": "primary",
                "prefer": i % 3,
                "old_mass": 1.0 / float(total),
                "origin_round": "origin171_stage",
            }
        )
    assert len(bank) == 1372
    return bank


def load_historical_q0_panel():
    return mut169.panel(
        {
            l: [
                OLD166 / "exp_a_counterfactual166" / f"{l}_cf.jsonl.gz",
                PREV168 / f"{l}_cf.jsonl.gz",
                PREV168 / f"check_{l}.jsonl.gz",
                RUN169 / f"options_{l}.jsonl.gz",
            ]
            for l in FAMILY
        },
        fresh=False,
    )


def load_fork_panel_from(base_dir: Path, prefix: str):
    fam_counts = Counter(FAMILY.values())
    n_fams = len(fam_counts)
    tags, gains_mat, costs_mat, lo_mat, hi_mat, weights, s1_flags, lanes = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for lane in FAMILY:
        with gzip.open(base_dir / f"{prefix}_{lane}.jsonl.gz", "rt") as f:
            rows = [json.loads(l) for l in f]
        w_root = 1.0 / (len(rows) * fam_counts[FAMILY[lane]] * n_fams)
        for r in rows:
            tags.append(mut170.tag_fork_row(r))
            weights.append(w_root)
            s1_flags.append(bool(r["s1_flip"]))
            lanes.append(lane)
            acts = r["actions"]
            utils = r["utilities"]
            costs = r["costs_us"]
            a0, u0 = acts["q0"], utils["q0"]
            g_row = [0.0, 0.0, 0.0, 0.0]
            lo_row = [0.0, 0.0, 0.0, 0.0]
            hi_row = [0.0, 0.0, 0.0, 0.0]
            c_row = [
                float(costs["q0_q0"]),
                float(costs["q0_q1"]),
                float(costs["q0_q2"]),
                0.0,
            ]
            for q in range(3):
                aq = acts[f"q0_q{q}"]
                uq = utils[f"q0_q{q}"]
                if aq == a0:
                    g_row[q] = lo_row[q] = hi_row[q] = 0.0
                elif uq is not None and u0 is not None:
                    d = float(uq - u0)
                    g_row[q] = lo_row[q] = hi_row[q] = d
                else:
                    g_row[q], lo_row[q], hi_row[q] = 0.0, -2.0, 2.0
            gains_mat.append(g_row)
            lo_mat.append(lo_row)
            hi_mat.append(hi_row)
            costs_mat.append(c_row)
    return (
        np.asarray(tags, dtype=np.int64),
        np.asarray(gains_mat, dtype=np.float64),
        np.asarray(costs_mat, dtype=np.float64),
        np.asarray(lo_mat, dtype=np.float64),
        np.asarray(hi_mat, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
        np.asarray(s1_flags, dtype=bool),
        lanes,
    )


def run_or_load_exact_regret():
    ttt_p = RUN / "regret172_ttt.json"
    oth_p = RUN / "regret172_oth6.json"
    if OFFLINE_REPLAY:
        return json.loads(ttt_p.read_text()), json.loads(oth_p.read_text())

    def eval_lane(lane: str, n_pos: int, seed: int, budget_us: int):
        obs = (
            OLD166
            / "exp_b_observers166"
            / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
        )
        res = {}
        for ctrl, okind, opath in (
            ("fixed", "stat", "none"),
            ("signed_switch", "plastic_ctm", str(obs)),
            ("budget_alloc", "plastic_ctm", str(obs)),
            ("budget_alloc_gpu", "plastic_ctm", str(obs)),
        ):
            raw = subprocess.check_output(
                [
                    str(BIN),
                    "--coevol166",
                    "exact_regret",
                    lane,
                    str(n_pos),
                    str(seed),
                    str(budget_us),
                    ctrl,
                    okind,
                    opath,
                    "none",
                    "hard",
                ],
                text=True,
                timeout=120,
            )
            res[ctrl] = json.loads(raw)
        return {
            "lane": lane,
            "positions": n_pos,
            "seed": seed,
            "budget_us": budget_us,
            "hard_budget": True,
            "arms": res,
        }

    ttt = eval_lane("tictactoe", 64, 1720300, 4000)
    oth = eval_lane("othello6", 64, 1720300, 4000)
    ttt_p.write_text(json.dumps(ttt, indent=2) + "\n")
    oth_p.write_text(json.dumps(oth, indent=2) + "\n")
    return ttt, oth


def main():
    tx, tq, ty, _, _, _ = load_historical_q0_panel()
    n0 = np.bincount(tq, minlength=3)
    mu = np.bincount(tq, ty, minlength=3) / np.maximum(n0, 1)

    sel_x, sel_g, sel_c, sel_lo, sel_hi, sel_w, sel_s1, _ = load_fork_panel_from(
        RUN170, "forks170"
    )
    ch_x, ch_g, ch_c, ch_lo, ch_hi, ch_w, ch_s1, _ = load_fork_panel_from(
        RUN170, "challenge170"
    )
    n_sel, n_ch = len(sel_x), len(ch_x)
    row_sel = np.arange(n_sel)
    row_ch = np.arange(n_ch)

    bank = load_lineage_bank_172()
    used = set()
    out = []
    sigs = []
    for item in bank:
        cid, op, prefer, prior = (
            item["id"],
            item["operator"],
            item["prefer"],
            item["old_mass"],
        )
        v = int(hashlib.sha256(cid.encode()).hexdigest()[:12], 16)
        base = sum(1 << k for k in opt169.SPECS[op])
        mask = base | (v % 8192)
        other = (prefer + 1 + (v // 8192) % 2) % 3
        strength = (0.25, 0.5, 1.0, 2.0, 4.0)[(v // 16384) % 5]
        while (mask, prefer, other, strength) in used:
            mask = ((mask + 1) | base) % 8192
            if mask == 0:
                mask = base
        used.add((mask, prefer, other, strength))

        d_idx = mut170.evaluate_rule(
            tx, tq, ty, n0, mu, sel_x, mask, prefer, other, strength
        )
        sig = hashlib.sha256(d_idx.astype("i1").tobytes()).hexdigest()[:20]
        sigs.append(sig)
        gv = sel_g[row_sel, d_idx]
        cv = sel_c[row_sel, d_idx]
        out.append(
            {
                "parent": cid,
                "origin_round": item["origin_round"],
                "operator": op,
                "mask": int(mask),
                "queries": [int(prefer), int(other)],
                "strength": float(strength),
                "stops": int(np.sum(d_idx == 3)),
                "gain": float(sel_w @ gv),
                "us": float(sel_w @ cv),
                "delayed_unchanged": float((sel_w * (~sel_s1)) @ gv),
                "signature": sig,
                "old_mass": float(prior),
                "parent_requalified": False,
            }
        )

    members = Counter(sigs)
    gain_arr = np.array([r["gain"] for r in out])
    cost_arr = np.array([r["us"] for r in out])
    old_w = np.array([r["old_mass"] for r in out])
    class_sizes = np.array([members[s] for s in sigs], dtype=np.float64)
    cbar = float(cost_arr.mean())
    log_cost_eff = 0.25 * (
        np.clip(gain_arr / 0.1, -1.0, 1.0) - (cost_arr - cbar) / max(cbar, 1e-12)
    )
    w_cost_eff = (old_w / class_sizes) * np.exp(log_cost_eff)
    w_cost_eff /= w_cost_eff.sum()
    for r, wv in zip(out, w_cost_eff):
        r["proposal_mass_cost_ledger"] = float(wv)
        r["equivalence_class_size"] = int(members[r["signature"]])

    best_by_sig = {}
    for idx, r in enumerate(out):
        s = r["signature"]
        if (
            s not in best_by_sig
            or r["proposal_mass_cost_ledger"]
            > out[best_by_sig[s]]["proposal_mass_cost_ledger"]
        ):
            best_by_sig[s] = idx
    distinct_indices = sorted(
        best_by_sig.values(),
        key=lambda i: out[i]["proposal_mass_cost_ledger"],
        reverse=True,
    )[:64]

    ch_mix_g = np.zeros(n_ch)
    ch_mix_lo = np.zeros(n_ch)
    ch_mix_hi = np.zeros(n_ch)
    ch_mix_c = np.zeros(n_ch)
    w_pick = np.array([out[i]["proposal_mass_cost_ledger"] for i in distinct_indices])
    w_pick /= w_pick.sum()
    for j, wi in zip(distinct_indices, w_pick):
        r = out[j]
        d_ch = mut170.evaluate_rule(
            tx,
            tq,
            ty,
            n0,
            mu,
            ch_x,
            r["mask"],
            r["queries"][0],
            r["queries"][1],
            r["strength"],
        )
        gv = ch_g[row_ch, d_ch]
        cv = ch_c[row_ch, d_ch]
        ch_mix_g += wi * (gv - ch_g[:, 2])
        ch_mix_lo += wi * (ch_lo[row_ch, d_ch] - ch_hi[:, 2])
        ch_mix_hi += wi * (ch_hi[row_ch, d_ch] - ch_lo[:, 2])
        ch_mix_c += wi * (cv - ch_c[:, 2])

    desc_path = D / "descendants172.jsonl"
    desc_path.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in out)
    )

    ttt_reg, oth_reg = run_or_load_exact_regret()
    res171 = json.loads((DOC171 / "result.json").read_text())

    lineage_report = {
        "schema": "origin172_lineage_postdag/v1",
        "parents": len(out),
        "unique_specs": len(used),
        "unique_behavioral_signatures": len(members),
        "duplicate_signatures_quotiented": len(out) - len(members),
        "selection_roots": n_sel,
        "challenge_roots": n_ch,
        "challenge_mixture_minus_fixed_q0q2": {
            "paired_delta": float(ch_w @ ch_mix_g),
            "censored_bounds": [float(ch_w @ ch_mix_lo), float(ch_w @ ch_mix_hi)],
            "cost_delta_us": float(ch_w @ ch_mix_c),
        },
        "recovered_components_for_budget_alloc_gpu": {
            "retained_load_bearing_1_lifetime_age": "blocks_done >= 4 and focus_done * 3 <= blocks_done maturity floor",
            "retained_load_bearing_2_top2_majority": 'Origin169 option169 feature "top two have majority" (x[1]+x[2] >= 0.50) prevents wide-board (K >> N) FocusTop2 starvation on 15x15 Gomoku / Rapfi NNUE without per-game tuning',
            "removed_destructive_under_hard_budget": "prior_switch early stopping (forfeited 50-75% of HardBudget)",
            "new_stage0_prior_aligned_prefetch": "Tier-1 [root] + Tier-12 [top-12 prior children] when |legal| > 11 eliminates 66-95% MctsNode.candidates OnceLock ShortRollout poisoning",
            "new_voi_mid_search_gpu_eval": "Calibrated 2-ply uncached PV GPU re-prefetch (ComputeAction166::GpuEval) with immediate targeted iterate_from_edge backup under HardBudget(8000 us)",
        },
        "exact_simple_regret_hard_4000us": {
            "tictactoe": ttt_reg,
            "othello6": oth_reg,
        },
        "separate_ledgers": {
            "cost_option_block2_ledger": {
                "namespace": "origin172/lineage_1372_cost_us",
                "parents": len(out),
                "distinct_behavioral_signatures": len(members),
                "duplicate_evidence_collapsed": len(out) - len(members),
            },
            "origin171_endpoint_1_latency_ref": res171[
                "mathharness_isolated_endpoint_ledgers"
            ]["endpoint_1_latency"],
            "origin171_endpoint_2_learning_ref": {
                "verdict": res171["mathharness_isolated_endpoint_ledgers"][
                    "endpoint_2_learning"
                ]["verdict"],
                "selected_arm": res171["mathharness_isolated_endpoint_ledgers"][
                    "endpoint_2_learning"
                ]["selected_arm"],
            },
            "origin171_endpoint_3_arena_ref": {
                "verdict": res171["mathharness_isolated_endpoint_ledgers"][
                    "endpoint_3_arena"
                ]["verdict"],
            },
        },
        "descendants_sha256": digest(desc_path),
        "parent_requalified": False,
    }
    (D / "lineage172.json").write_text(
        json.dumps(lineage_report, indent=2, allow_nan=False) + "\n"
    )

    frozen_ctrl = {
        "schema": "origin172_frozen_controller_postdag/v1",
        "controller_mode": 'ControllerMode166::BudgetAllocGpu ("budget_alloc_gpu")',
        "rust_consumption_points": [
            "src/mcts/controller166.rs::ControllerState166::choose_action_with_context (ControllerMode166::BudgetAllocGpu)",
            "src/mcts/controller166.rs::ControllerState166::should_invoke_observer",
            "src/mcts/coevol166.rs::BatchedGpuEval::prefetch_prior_aligned_stage0",
            "src/mcts/coevol166.rs::BatchedGpuEval::prefetch_uncached_pv_frontier",
            "src/mcts/coevol166.rs::run_coevol_search_ex",
            "src/mcts/coevol166.rs::run_rapfi_search170",
            "src/mcts/coevol166.rs::run_arena_rapfi_mode (freestyle & freestyle_fair)",
            "src/mcts/tie162.rs::decide162 (Tie162::Eb)",
        ],
        "observer_role": "CPU PlasticCTM (LOFGO) provides statistical forecasts only; zero direct move authority.",
        "zero_salvage_kkt_invariant": "Under per-move HardBudget, never returns Stop while remaining_ns > 0.",
        "stage0_prior_aligned_prefetch": "If |legal| <= 11: 1 Tier-12 batch covers [root + all children]; if |legal| > 11: Tier-1 [root] + Tier-12 [top-12 prior children] (when rem_ns > 3.6ms).",
        "mid_search_voi_gpu_eval": "After blocks_done >= 2, triggers ComputeAction166::GpuEval on up to 12 uncached top-8 root challengers + top-3 depth-2 PV replies (max_gpu_evals = 3) when rem_ns > gpu_call_budget_ns and contested/VOI positive, immediately backing up touched PV edges via iterate_from_edge.",
        "majority_gate_focus_top2": "Requires blocks_done >= 4, focus_done * 3 <= blocks_done, top12_share = x[1] + x[2] >= 0.50, contested SNR band 0 < gap_12 < 1.25 * max(top1_std, 0.02), and r_focus > r_cpu + 0.02.",
        "fallback_rule_ood": "conformal_fallback_active (observer_resid_ema > 0.35 or non-finite) -> CpuFastBlock",
        "two_block_continuation_activation": "SHADOW_HOLD",
        "active_origin172_arms": {
            "quartz_p1_arm": "budget_alloc_gpu + CPU PlasticCTM (LOFGO) + Tie162::Eb under symmetric HardBudget(8000us)",
            "origin171_ref_arm": "budget_alloc + CPU PlasticCTM (LOFGO) + Tie162::Eb under symmetric HardBudget(8000us)",
            "baseline_arm": "fixed_v5eb (stat/none) + Tie162::Eb under symmetric HardBudget(8000us)",
        },
        "production_promotion": "HOLD",
    }
    (D / "frozen_controller.json").write_text(
        json.dumps(frozen_ctrl, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"C03 DONE: {len(out)} rules -> {len(members)} distinct sigs | "
        f"TTT regret fixed={ttt_reg['arms']['fixed']['mean_exact_simple_regret']:.4f} "
        f"signed={ttt_reg['arms']['signed_switch']['mean_exact_simple_regret']:.4f} "
        f"alloc={ttt_reg['arms']['budget_alloc']['mean_exact_simple_regret']:.4f} "
        f"alloc_gpu={ttt_reg['arms']['budget_alloc_gpu']['mean_exact_simple_regret']:.4f} | "
        f"Oth6 regret fixed={oth_reg['arms']['fixed']['mean_exact_simple_regret']:.4f} "
        f"signed={oth_reg['arms']['signed_switch']['mean_exact_simple_regret']:.4f} "
        f"alloc={oth_reg['arms']['budget_alloc']['mean_exact_simple_regret']:.4f} "
        f"alloc_gpu={oth_reg['arms']['budget_alloc_gpu']['mean_exact_simple_regret']:.4f}"
    )


if __name__ == "__main__":
    main()
