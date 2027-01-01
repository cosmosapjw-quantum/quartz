"""C06 (N06): 1,331-lineage MathHarness evaluation with exact action-signature equivalence quotient
(zero duplicate evidence), single-component deletions (-lifetime, -visit_gap, -prior_switch),
four isolated endpoint ledgers (cost, value, policy, arena), and frozen_controller.json."""

from collections import Counter
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from common170 import D, DOC169, FAMILY, OLD166, PREV168, RUN, RUN169, digest
import option169 as opt169
import mutation169 as mut169

NAMES = mut169.NAMES
# Feature bit groups for N06 individual component deletions:
#   0: first switch (prior_switch)
#   1: visit tie, 2: clamped Q gap zero, 4: top2 majority, 5: gap within edge SD, 6: top share>1/2, 10: gap13>gap12, 12: lead>1/4 (visit_gap)
#   8: depth > 6, 7: prior KL > 1 nat, 3: TV >= visit lead, 9: tv positive (lifetime/trajectory age)
COMPONENT_BITS = {
    "prior_switch": [0],
    "visit_gap": [1, 2, 4, 5, 6, 10, 12],
    "lifetime_age": [3, 7, 8, 9],
}


def tag_fork_row(r):
    x = tuple(r["x_after_q0"])
    bits = opt169.context(bool(r["s1_flip"]), x) + (
        x[1] > 0.5,
        x[10] > 0.25,
        x[13] > 0.5,
        x[8] > 0.0,
        x[4] > x[3],
        x[5] > x[6],
        x[1] - x[2] > 0.25,
    )
    return sum((int(v) << i) for i, v in enumerate(bits))


def load_lineage_bank():
    """Read all 1,311 Origin169 descendants + 20 Origin169 R01-C10 stage mutations = 1,331 lineage rules."""
    rows169 = [
        json.loads(l)
        for l in (DOC169 / "descendants169.jsonl").read_text().splitlines()
    ]
    assert len(rows169) == 1311
    mass_sum = sum(r["proposal_mass"] for r in rows169)
    assert abs(mass_sum - 1.0) < 1e-7
    bank = []
    for r in rows169:
        bank.append(
            {
                "id": r["parent"],
                "operator": r["operator"],
                "prefer": r["queries"][0],
                "old_mass": r["proposal_mass"] * (1311.0 / 1331.0),
                "origin_round": "origin169_inherited",
            }
        )
    stages169 = re.findall(
        r"^## ([RC]\d\d) ", (DOC169 / "LAB.md").read_text(), flags=re.M
    )
    assert len(stages169) == 20
    for i, st in enumerate(stages169):
        bank.append(
            {
                "id": f"169-{st}",
                "operator": "primary",
                "prefer": i % 3,
                "old_mass": 1.0 / 1331.0,
                "origin_round": "origin169_stage",
            }
        )
    assert len(bank) == 1331
    return bank


def load_historical_q0_panel():
    """Historical training table strictly from Origin166 + Origin168 + Origin169."""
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


def load_fork_panel(prefix: str):
    """Load exact same-root counterfactual forks where ALL 4 actions {-1, 0, 1, 2} are observed per root."""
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
        with gzip.open(RUN / f"{prefix}_{lane}.jsonl.gz", "rt") as f:
            rows = [json.loads(l) for l in f]
        w_root = 1.0 / (len(rows) * fam_counts[FAMILY[lane]] * n_fams)
        for r in rows:
            tags.append(tag_fork_row(r))
            weights.append(w_root)
            s1_flags.append(bool(r["s1_flip"]))
            lanes.append(lane)
            acts = r["actions"]
            utils = r["utilities"]
            costs = r["costs_us"]
            a0, u0 = acts["q0"], utils["q0"]
            # Index order: 0->q0, 1->q1, 2->q2, 3->stop(-1)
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


def evaluate_rule(tx, tq, ty, n0, mu, x_tags, mask, prefer, other, strength):
    code = (tx & mask) * 3 + tq
    n = np.bincount(code, minlength=3 * 8192)
    sums = np.bincount(code, ty, minlength=3 * 8192)

    def pred(j):
        a = strength * math.sqrt(float(n0[j]))
        idx = (x_tags & mask) * 3 + j
        return (sums[idx] + a * mu[j]) / (n[idx] + a)

    dp, do = pred(prefer), pred(other)
    # 0, 1, 2 for queries; 3 for stop (-1)
    d_idx = np.where(np.maximum(dp, do) <= 0.0, 3, np.where(dp >= do, prefer, other))
    return d_idx


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    tx, tq, ty, _, _, _ = load_historical_q0_panel()
    n0 = np.bincount(tq, minlength=3)
    mu = np.bincount(tq, ty, minlength=3) / np.maximum(n0, 1)

    sel_x, sel_g, sel_c, sel_lo, sel_hi, sel_w, sel_s1, sel_lanes = load_fork_panel(
        "forks170"
    )
    ch_x, ch_g, ch_c, ch_lo, ch_hi, ch_w, ch_s1, ch_lanes = load_fork_panel(
        "challenge170"
    )
    n_sel = len(sel_x)
    n_ch = len(ch_x)
    row_idx_sel = np.arange(n_sel)
    row_idx_ch = np.arange(n_ch)

    bank = load_lineage_bank()
    used = set()
    out = []
    signatures = []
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

        d_idx = evaluate_rule(tx, tq, ty, n0, mu, sel_x, mask, prefer, other, strength)
        sig = hashlib.sha256(d_idx.astype("i1").tobytes()).hexdigest()[:20]
        signatures.append(sig)
        g_vec = sel_g[row_idx_sel, d_idx]
        c_vec = sel_c[row_idx_sel, d_idx]
        gain = float(sel_w @ g_vec)
        cost_us = float(sel_w @ c_vec)
        delayed = float((sel_w * (~sel_s1)) @ g_vec)
        out.append(
            {
                "parent": cid,
                "origin_round": item["origin_round"],
                "operator": op,
                "mask": int(mask),
                "queries": [int(prefer), int(other)],
                "strength": float(strength),
                "stops": int(np.sum(d_idx == 3)),
                "gain": gain,
                "us": cost_us,
                "delayed_unchanged": delayed,
                "signature": sig,
                "old_mass": float(prior),
                "parent_requalified": False,
            }
        )

    # Exact action-signature equivalence class quotient (zero duplicate behavioral evidence!)
    members = Counter(signatures)
    gain_arr = np.array([r["gain"] for r in out])
    cost_arr = np.array([r["us"] for r in out])
    old_w = np.array([r["old_mass"] for r in out])
    class_sizes = np.array([members[s] for s in signatures], dtype=np.float64)
    cbar = float(cost_arr.mean())

    # Separate weight ledgers (cost-efficiency vs utility-only), strictly quotiented by equivalence class size
    log_cost_eff = 0.25 * (
        np.clip(gain_arr / 0.1, -1.0, 1.0) - (cost_arr - cbar) / max(cbar, 1e-12)
    )
    # Clone-invariant update: normalize class prior mass across distinct classes, divide within class
    w_cost_eff = (old_w / class_sizes) * np.exp(log_cost_eff)
    w_cost_eff /= w_cost_eff.sum()
    for r, wv in zip(out, w_cost_eff):
        r["proposal_mass_cost_ledger"] = float(wv)
        r["equivalence_class_size"] = int(members[r["signature"]])

    # Individual component deletion ablations (-prior_switch, -visit_gap, -lifetime_age) across all 1,331 rules
    comp_ablation = {}
    for comp_name, bits in COMPONENT_BITS.items():
        clear_mask = ~sum(1 << b for b in bits) & 8191
        dgains, dcosts, sig_changes = [], [], 0
        for r in out:
            m_del = r["mask"] & clear_mask
            d_del = evaluate_rule(
                tx,
                tq,
                ty,
                n0,
                mu,
                sel_x,
                m_del,
                r["queries"][0],
                r["queries"][1],
                r["strength"],
            )
            g_del = float(sel_w @ sel_g[row_idx_sel, d_del])
            c_del = float(sel_w @ sel_c[row_idx_sel, d_del])
            dgains.append(g_del - r["gain"])  # positive means deleting component HELPED
            dcosts.append(c_del - r["us"])
            if (
                hashlib.sha256(d_del.astype("i1").tobytes()).hexdigest()[:20]
                != r["signature"]
            ):
                sig_changes += 1
        comp_ablation[f"drop_{comp_name}"] = {
            "rules_behavior_changed": sig_changes,
            "mean_gain_change_on_drop": float(np.mean(dgains)),
            "mean_cost_us_change_on_drop": float(np.mean(dcosts)),
            "rules_improved_when_dropped": int(sum(x > 1e-9 for x in dgains)),
            "rules_hurt_when_dropped": int(sum(x < -1e-9 for x in dgains)),
        }

    # Evaluate top distinct equivalence-class representatives (up to 64 distinct signatures!) on disjoint challenge170 panel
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
    ch_sigs = set()
    w_pick = np.array([out[i]["proposal_mass_cost_ledger"] for i in distinct_indices])
    w_pick /= w_pick.sum()

    for j, wi in zip(distinct_indices, w_pick):
        r = out[j]
        d_ch = evaluate_rule(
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
        sg = hashlib.sha256(d_ch.astype("i1").tobytes()).hexdigest()[:20]
        ch_sigs.add(sg)
        gv = ch_g[row_idx_ch, d_ch]
        cv = ch_c[row_idx_ch, d_ch]
        r["challenge170"] = {
            "gain_vs_q0_stop": float(ch_w @ gv),
            "gain_vs_q0_q2": float(ch_w @ (gv - ch_g[:, 2])),
            "cost_us": float(ch_w @ cv),
            "signature": sg,
        }
        ch_mix_g += wi * (gv - ch_g[:, 2])
        ch_mix_lo += wi * (ch_lo[row_idx_ch, d_ch] - ch_hi[:, 2])
        ch_mix_hi += wi * (ch_hi[row_idx_ch, d_ch] - ch_lo[:, 2])
        ch_mix_c += wi * (cv - ch_c[:, 2])

    # Stratified root bootstrap (4,000 draws) on challenge170 paired delta vs unconditional (q0, q2)
    rng = np.random.default_rng(1706)
    boot_delta = np.zeros(4000)
    fam_counts = Counter(FAMILY.values())
    n_fams = len(fam_counts)
    for lane in FAMILY:
        idxs = [i for i, l in enumerate(ch_lanes) if l == lane]
        vals = ch_mix_g[idxs]
        n_l = len(vals)
        factor = 1.0 / (n_fams * fam_counts[FAMILY[lane]])
        w_b = rng.multinomial(n_l, np.ones(n_l) / n_l, size=4000)
        boot_delta += (w_b @ vals) * (factor / n_l)

    paired_delta = float(ch_w @ ch_mix_g)
    lo_delta = float(ch_w @ ch_mix_lo)
    hi_delta = float(ch_w @ ch_mix_hi)
    cost_delta = float(ch_w @ ch_mix_c)
    boot95 = np.quantile(boot_delta, [0.025, 0.975]).tolist()
    activate_continuation = boot95[0] > 0.0 and lo_delta > 0.0

    # Save descendants170.jsonl
    desc_path = D / "descendants170.jsonl"
    desc_path.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in out)
    )

    # Build 4 strictly separated MathHarness endpoint ledgers (no cross-unit pooling!)
    res169 = json.loads((DOC169 / "result.json").read_text())
    ledgers = {
        "cost_option_block2_ledger": {
            "namespace": "origin170/n06_same_root_option_cost_us",
            "unit": "utility_and_relative_us",
            "parents": len(out),
            "distinct_behavioral_signatures": len(members),
            "duplicate_evidence_collapsed": len(out) - len(members),
            "top_distinct_signature_mass": float(
                max(
                    sum(
                        r["proposal_mass_cost_ledger"]
                        for r in out
                        if r["signature"] == s
                    )
                    for s in members
                )
            ),
        },
        "value_mse_ledger_reference": {
            "namespace": "origin169_to_170/value_mse_common5_common4",
            "unit": "value_mse_exp_weight",
            "weights_from_origin169": res169["planner_only"]["common5"],
            "note": "Updated independently after C08 4-panel training; never merged with cost or arena ledgers.",
        },
        "policy_ce_ledger_reference": {
            "namespace": "origin169_to_170/policy_ce_7families",
            "unit": "policy_ce_exp_weight",
            "weights_from_origin169": res169["planner_only"]["ce"],
            "note": "Updated independently after C08 4-panel training.",
        },
        "arena_score_ledger_reference": {
            "namespace": "origin170/n09_same_evaluator_hard8ms",
            "unit": "paired_win_score",
            "status": "pending_C09_hard_budget_8ms_paired_arenas",
        },
    }

    mut_report = {
        "schema": "origin170_mutation_n06/v1",
        "parents": len(out),
        "unique_specs": len(used),
        "unique_behavioral_signatures_on_selection": len(members),
        "duplicate_signatures_quotiented": len(out) - len(members),
        "selection_roots": n_sel,
        "challenge_roots": n_ch,
        "challenge_distinct_representatives": len(distinct_indices),
        "challenge_distinct_signatures": len(ch_sigs),
        "gain_range_selection": [float(gain_arr.min()), float(gain_arr.max())],
        "cost_center_us_selection": cbar,
        "component_deletions": comp_ablation,
        "challenge_mixture_minus_fixed_q0q2": {
            "paired_delta": paired_delta,
            "censored_bounds": [lo_delta, hi_delta],
            "cost_delta_us": cost_delta,
            "bootstrap95": boot95,
            "contributing_roots": int(np.sum(np.abs(ch_mix_g) > 1e-12)),
        },
        "separate_ledgers": ledgers,
        "attribution": "All 1,331 lineage descendants evaluated with clone-invariant signature quotienting; parent_requalified=False throughout.",
        "descendants_sha256": digest(desc_path),
    }
    (D / "mutation170.json").write_text(
        json.dumps(mut_report, indent=2, allow_nan=False) + "\n"
    )

    # Freeze N06 controller contract
    frozen_ctrl = {
        "schema": "origin170_frozen_controller_n06/v1",
        "rust_consumption_points": [
            "src/mcts/controller166.rs::ControllerState166::choose_action",
            "src/mcts/controller166.rs::ControllerState166::should_invoke_observer",
            "src/mcts/coevol166.rs::run_coevol_search_ex",
            "src/mcts/tie162.rs::decide162 (Tie162::Eb)",
        ],
        "observer_role": "CPU PlasticCTM (src/mcts/observer166.rs) supplies statistical telemetry forecasts only; zero direct move authority.",
        "cost_unit": "utility_per_microsecond (rho_ms = 1000 * rho_us)",
        "fallback_rule_for_unobserved_or_ood_states": "conformal_fallback_active (observer_resid_ema > 0.35 or non-finite) -> revert immediately to FixedV5Eb (CpuFastBlock).",
        "two_block_continuation_activation": "ACTIVE"
        if activate_continuation
        else "SHADOW_HOLD",
        "hold_evidence": mut_report["challenge_mixture_minus_fixed_q0q2"],
        "active_n09_arms": {
            "quartz_arm": "signed_switch + CPU PlasticCTM (LOFGO) + Tie162::Eb under symmetric HardBudget(8000us)",
            "baseline_arm": "fixed_v5eb (stat observer=none) + Tie162::Eb under symmetric HardBudget(8000us)",
        },
        "production_promotion": "HOLD",
    }
    (D / "frozen_controller.json").write_text(
        json.dumps(frozen_ctrl, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"N06 mutation170 & frozen_controller written: {len(out)} rules -> {len(members)} distinct signatures, "
        f"challenge delta vs q0q2={paired_delta:+.5f} (95% {boot95}, bounds [{lo_delta:+.4f}, {hi_delta:+.4f}]), "
        f"activation={frozen_ctrl['two_block_continuation_activation']}"
    )


if __name__ == "__main__":
    main()
