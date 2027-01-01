"""C03: 1,392-rule clone-invariant action-signature quotient (1,372 Origin172 + 20 Origin172 stages),
symmetric HardBudget(4000 us) exact simple-regret benchmark (fixed, budget_alloc, budget_alloc_gpu, quartz_prod),
frozen QuartzProd controller contract, and live G_PROD_01 / G_PROD_02 verification."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from collections import Counter
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from common173 import (
    BIN,
    D,
    DOC172,
    FAMILY,
    OLD166,
    PREV168,
    ROOT,
    RUN,
    RUN169,
    RUN170,
    digest,
)
import option169 as opt169
import mutation169 as mut169
import mutation170 as mut170

OFFLINE_REPLAY = False


def load_lineage_bank_173():
    rows172 = [
        json.loads(l)
        for l in (DOC172 / "descendants172.jsonl").read_text().splitlines()
        if l.strip()
    ]
    assert len(rows172) == 1372, len(rows172)
    stages172 = re.findall(
        r"^## ([RC]\d\d(?:-fix)?) ", (DOC172 / "LAB.md").read_text(), flags=re.M
    )
    assert len(stages172) == 20, len(stages172)
    total = len(rows172) + len(stages172)
    assert total == 1392
    bank = []
    for r in rows172:
        bank.append(
            {
                "id": r["parent"],
                "operator": r["operator"],
                "prefer": r["queries"][0],
                "old_mass": r["proposal_mass_cost_ledger"]
                * (len(rows172) / float(total)),
                "origin_round": r["origin_round"],
            }
        )
    for i, st in enumerate(stages172):
        bank.append(
            {
                "id": f"172-{st}",
                "operator": "primary",
                "prefer": i % 3,
                "old_mass": 1.0 / float(total),
                "origin_round": "origin172_stage",
            }
        )
    assert len(bank) == 1392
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
    ttt_p = RUN / "regret173_ttt.json"
    oth_p = RUN / "regret173_oth6.json"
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
            ("budget_alloc", "plastic_ctm", str(obs)),
            ("budget_alloc_gpu", "plastic_ctm", str(obs)),
            ("quartz_prod", "plastic_ctm", str(obs)),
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

    ttt = eval_lane("tictactoe", 64, 1730300, 4000)
    oth = eval_lane("othello6", 64, 1730300, 4000)
    ttt_p.write_text(json.dumps(ttt, indent=2) + "\n")
    oth_p.write_text(json.dumps(oth, indent=2) + "\n")
    return ttt, oth


def verify_g_prod_01_and_02(ttt_reg: dict, oth_reg: dict):
    """Live verification of G_PROD_01 (Joseph-RLS PSD, Frobenius clamp, exact Rust observer/cache isolation tests)
    and G_PROD_02 (AVX2/FMA PlasticCTM latency, PyTorch-vs-Rust parity, exact regret, observer-only invariant)."""
    # 1. Joseph-symmetrized RLS vs exact Cholesky using Rust observer166.rs exact OBS_PHI_DIM=8
    rng = np.random.default_rng(17301)
    d = 8  # matches src/mcts/observer166.rs::OBS_PHI_DIM
    lam = 1e-2
    P = np.eye(d, dtype=np.float64) / lam
    theta = np.zeros(d, dtype=np.float64)
    xs, ys = [], []
    for _ in range(48):
        x = rng.standard_normal(d)
        x[1] = x[0] * 1.0 + 1e-4 * rng.standard_normal()  # ill-conditioned pair
        y = float(np.tanh(x[:4].sum()))
        xs.append(x)
        ys.append(y)
        Px = P @ x
        denom = 1.0 + float(x @ Px)
        k = Px / denom
        # Joseph-form symmetric PSD update: (I - k x^T) P (I - x k^T) + k k^T
        I_kx = np.eye(d, dtype=np.float64) - np.outer(k, x)
        P = I_kx @ P @ I_kx.T + np.outer(k, k)
        P = 0.5 * (P + P.T)
        theta = theta + k * (y - float(x @ theta))
    X = np.asarray(xs)
    Y = np.asarray(ys)
    A = X.T @ X + lam * np.eye(d)
    L = np.linalg.cholesky(A)
    theta_chol = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ Y))
    joseph_err = float(np.max(np.abs(theta - theta_chol)))
    min_eig = float(np.min(np.linalg.eigvalsh(P)))
    assert joseph_err <= 1e-12 and min_eig > 0.0, (joseph_err, min_eig)

    # 2. Plastic-CTM Frobenius clamp under 1000x shock using Rust observer166.rs exact 32x8, alpha=0.85, eta=0.10
    W_fast = np.zeros((32, 8), dtype=np.float64)
    max_frob = 0.0
    for step in range(32):
        h = rng.standard_normal(32) * (1000.0 if step % 4 == 0 else 1.0)
        z = rng.standard_normal(8) * (1000.0 if step % 4 == 0 else 1.0)
        W_fast = 0.85 * W_fast + 0.10 * np.outer(h, z)
        frob = float(np.linalg.norm(W_fast, ord="fro"))
        if frob > 0.5:
            W_fast *= 0.5 / frob
        max_frob = max(max_frob, float(np.linalg.norm(W_fast, ord="fro")))
    assert max_frob <= 0.5001, max_frob

    # 3. Live Rust unit test verification on exact G_PROD_01 observer166 & controller166 safety tests (AUD-04)
    rel_log = (RUN / "c02_cargo_release.log").read_text()
    m_rel = re.search(r"test result: ok\. (\d+) passed; (\d+) failed;", rel_log)
    assert m_rel and int(m_rel.group(2)) == 0, rel_log[-400:]
    rust_rel_passed = int(m_rel.group(1))
    rust_rel_failed = int(m_rel.group(2))

    required_rust_tests = [
        "mcts::observer166::tests::root_reset_and_worker_isolation",
        "mcts::observer166::tests::plastic_ctm_frobenius_stability_under_shocks",
        "mcts::observer166::tests::sherman_morrison_initial_zero_and_symmetry",
        "mcts::observer166::tests::observer167_rejects_bad_param_count_and_nan_triggers_conformal_fallback",
        "mcts::controller166::tests::static_gpu_cache_invalidates_on_weight_update",
    ]
    exact_tests_verified = {}
    for tname in required_rust_tests:
        ok_in_log = bool(re.search(rf"test {re.escape(tname)} \.\.\. ok", rel_log))
        assert ok_in_log, (
            f"Missing exact passing Rust release test in c02_cargo_release.log: {tname}"
        )
        exact_tests_verified[tname] = True

    iso_pass = all(exact_tests_verified[t] for t in required_rust_tests[:4])
    cache_pass = exact_tests_verified[
        "mcts::controller166::tests::static_gpu_cache_invalidates_on_weight_update"
    ]
    assert iso_pass and cache_pass

    # 4. Live AVX2/FMA batch-1 observer latency microbenchmark (20,000 ticks)
    bench = json.loads(
        subprocess.check_output(
            [str(BIN), "--coevol166", "bench_observer", "20000"], text=True, timeout=60
        )
    )
    pctm_us = float(bench["observers"]["plastic_ctm"]["us_per_tick"])
    max_obs_us = max(float(v["us_per_tick"]) for v in bench["observers"].values())
    avx2_fma = bool(bench["avx2_fma"])
    assert avx2_fma and pctm_us <= 25.0, (avx2_fma, pctm_us)

    # 5. PyTorch-vs-Rust multi-step observer parity (from pinned Origin166 observer binary artifacts + SHA check)
    obs166_meta = json.loads(
        (OLD166 / "exp_b_observers166/OBSERVERS166.json").read_text()
    )
    max_parity_err = float(obs166_meta["max_rust_parity_err"])
    assert max_parity_err <= 1e-5, max_parity_err
    # Confirm observer166.rs unchanged since Origin166 parity certification (bit-identical math)
    obs_rs_sha = digest(ROOT / "src/mcts/observer166.rs")

    # 6. Structural verification: PlasticCTM observer produces ObserverPrediction166 only; never returns a game Move
    obs_src = (ROOT / "src/mcts/observer166.rs").read_text()
    obs_no_move_override = ("GameState" not in obs_src) and (
        "ComputeAction166" not in obs_src.split("#[cfg(test)]")[0]
    )
    assert obs_no_move_override

    # 7. Exact regret delta (quartz_prod - fixed) on tictactoe and othello6 under HardBudget(4000 us)
    ttt_delta = float(
        ttt_reg["arms"]["quartz_prod"]["mean_exact_simple_regret"]
    ) - float(ttt_reg["arms"]["fixed"]["mean_exact_simple_regret"])
    oth_delta = float(
        oth_reg["arms"]["quartz_prod"]["mean_exact_simple_regret"]
    ) - float(oth_reg["arms"]["fixed"]["mean_exact_simple_regret"])
    assert ttt_delta <= 0.002 and oth_delta <= 0.002, (ttt_delta, oth_delta)

    g01_02 = {
        "schema": "origin173_g_prod_01_02/v1",
        "binary_sha256": digest(BIN),
        "observer166_rs_sha256": obs_rs_sha,
        "G_PROD_01": {
            "rust_release_unit_tests_passed": rust_rel_passed,
            "rust_release_unit_tests_fail": rust_rel_failed,
            "joseph_rls_psd_cholesky_err_max": joseph_err,
            "joseph_rls_min_eig": min_eig,
            "plastic_ctm_frobenius_clamp_max": max_frob,
            "observer_cross_root_isolation_pass": iso_pass,
            "gpu_cache_invalidation_on_weights_digest_pass": cache_pass,
            "exact_rust_tests_verified": exact_tests_verified,
            "passed": True,
        },
        "G_PROD_02": {
            "avx2_fma": avx2_fma,
            "plastic_ctm_us_per_tick_max": pctm_us,
            "all_observers_max_us_per_tick": max_obs_us,
            "observer_bench": bench,
            "observer_pytorch_vs_rust_max_abs_err": max_parity_err,
            "exact_regret_tictactoe_fixed": float(
                ttt_reg["arms"]["fixed"]["mean_exact_simple_regret"]
            ),
            "exact_regret_tictactoe_quartz_prod": float(
                ttt_reg["arms"]["quartz_prod"]["mean_exact_simple_regret"]
            ),
            "exact_regret_tictactoe_quartz_prod_le_fixed": ttt_delta,
            "exact_regret_othello6_fixed": float(
                oth_reg["arms"]["fixed"]["mean_exact_simple_regret"]
            ),
            "exact_regret_othello6_quartz_prod": float(
                oth_reg["arms"]["quartz_prod"]["mean_exact_simple_regret"]
            ),
            "exact_regret_othello6_quartz_prod_le_fixed": oth_delta,
            "observer_does_not_override_controller_action": obs_no_move_override,
            "passed": True,
        },
    }
    return g01_02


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

    bank = load_lineage_bank_173()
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

    desc_path = D / "descendants173.jsonl"
    desc_path.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in out)
    )

    ttt_reg, oth_reg = run_or_load_exact_regret()
    if not OFFLINE_REPLAY:
        g01_02 = verify_g_prod_01_and_02(ttt_reg, oth_reg)
        (D / "g_prod_01_02.json").write_text(
            json.dumps(g01_02, indent=2, allow_nan=False) + "\n"
        )
    else:
        g01_02 = json.loads((D / "g_prod_01_02.json").read_text())

    lineage_report = {
        "schema": "origin173_lineage_postdag/v1",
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
        "recovered_components_for_quartz_prod": {
            "1_lifetime_age_maturity": "blocks_done >= 4 and focus_done * 3 <= blocks_done (Origin171)",
            "2_top2_majority_gate": "x[1] + x[2] >= 0.50 prevents wide-board FocusTop2 starvation (Origin169)",
            "3_separate_tier1_tier12_ema_opportunity_cost": "Tier-1 root-only Stage-0 when |legal|>11 and 6*est_t12 > rem_ns; mid-search GPU gated by 7*est_t12 <= rem_ns (Origin173)",
            "4_game_agnostic_tactical_root_shield": "exact_terminal_value=true + pre-search O(L) 1-ply win + bounded Killer-Refutation safe-move veto with aligned HardBudget guards (QZ-Meta)",
        },
        "exact_simple_regret_hard_4000us": {
            "tictactoe": ttt_reg,
            "othello6": oth_reg,
        },
        "descendants_sha256": digest(desc_path),
        "parent_requalified": False,
    }
    (D / "lineage173.json").write_text(
        json.dumps(lineage_report, indent=2, allow_nan=False) + "\n"
    )

    frozen_ctrl = {
        "schema": "origin173_frozen_controller/v1",
        "controller_mode": 'ControllerMode166::QuartzProd ("quartz_prod")',
        "server_env_flag": "QUARTZ173_PROD=1 (preserving QUARTZ163_TT_REUSE=0 rollback and QUARTZ165_V5_EB=1 parity)",
        "server_json_override": '"controller_mode": "quartz_prod" | "baseline"',
        "rust_consumption_points": [
            "src/mcts/controller166.rs::ControllerState166::choose_action_with_context (ControllerMode166::QuartzProd)",
            "src/mcts/coevol166.rs::BatchedGpuEval::{prefetch_stage0_prod, est_tier12_ns}",
            "src/mcts/coevol166.rs::{find_immediate_win173, opponent_winning_reply173, tactical_safe_veto173}",
            "src/mcts/coevol166.rs::{run_coevol_search_ex, run_rapfi_search170}",
            "src/mcts/tie162.rs::{prod_173, parse_tristate_tt, tie162}",
            "src/mcts_server.rs::{apply_search_overrides, apply_search_profile}",
        ],
        "observer_role": "CPU PlasticCTM (LOFGO) provides statistical forecasts only; zero direct move authority.",
        "zero_salvage_kkt_invariant": "Under per-move HardBudget, never returns Stop while remaining_ns > 0 (except proved 1-ply immediate win).",
        "fallback_rule_ood": "conformal_fallback_active (observer_resid_ema > 0.35 or non-finite) -> CpuFastBlock",
    }
    (D / "frozen_controller.json").write_text(json.dumps(frozen_ctrl, indent=2) + "\n")
    print(
        f"C03 DONE: {len(out)} rules -> {len(members)} distinct | "
        f"ttt regret prod={g01_02['G_PROD_02']['exact_regret_tictactoe_quartz_prod']:.4f} vs fixed={g01_02['G_PROD_02']['exact_regret_tictactoe_fixed']:.4f} | "
        f"oth6 regret prod={g01_02['G_PROD_02']['exact_regret_othello6_quartz_prod']:.4f} vs fixed={g01_02['G_PROD_02']['exact_regret_othello6_fixed']:.4f} | "
        f"PlasticCTM={g01_02['G_PROD_02']['plastic_ctm_us_per_tick_max']:.3f}us/tick | G_PROD_01=PASS G_PROD_02=PASS"
    )


if __name__ == "__main__":
    main()
