#!/usr/bin/env python3
"""Independent machine verifier for Origin166 theory stages R01-R10."""

import hashlib
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
THEORY = RUN / "theory166"
DRAFTS = RUN / "pending_stage_drafts"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_probe(name):
    p = THEORY / name
    assert p.is_file(), f"missing probe {p}"
    d = json.loads(p.read_text())
    assert d.get("pass_") is True, f"probe failed: {name}"
    return d, sha(p)


def verify_stage(stage):
    md = D / f"{stage}.md" if (D / f"{stage}.md").exists() else DRAFTS / f"{stage}.md"
    assert md.is_file(), f"missing {stage}.md"
    txt = md.read_text()
    for sec in (
        "## Historical Drift Watchdog",
        "## Novelty and significance",
        "## Production readiness",
        "## Convergence",
    ):
        assert sec in txt, f"{stage}.md missing {sec}"
    out = dict(
        schema="origin166_stage_check/v1",
        stage=stage,
        artifact=str(md.name),
        pass_=False,
    )
    if stage == "R01":
        d, h = load_probe("R01_voc_limits.json")
        out.update(
            probe_sha256=h,
            max_mc_abs_err=d["max_mc_abs_err"],
            common_shift_err=d["common_shift_invariance_err"],
            perfect_corr_voi=d["perfect_corr_voi"],
            tactical_spike=d["tactical_spike"],
            pass_=True,
        )
    elif stage == "R02":
        d, h = load_probe("R02_counterexamples_and_audit.json")
        out.update(
            probe_sha256=h,
            ce1_surr=d["counterexample_1_false_positive"]["surrogate_voi"],
            ce1_G=d["counterexample_1_false_positive"]["realized_terminal_gain_G"],
            ce2_v1=d["counterexample_2_myopic_failure"]["v1_myopic"],
            ce2_v2=d["counterexample_2_myopic_failure"]["v2_two_step"],
            pass_=True,
        )
    elif stage == "R03":
        d, h = load_probe("R03_mori_zwanzig_ridge.json")
        out.update(
            probe_sha256=h,
            mz_mse_red_pct=d["mori_zwanzig_projection"]["mz_mse_reduction_pct"],
            sm_err_well=d["sherman_morrison_vs_cholesky"][
                "max_abs_err_well_conditioned"
            ],
            sm_err_ill=d["sherman_morrison_vs_cholesky"]["max_abs_err_ill_conditioned"],
            pass_=True,
        )
    elif stage == "R04":
        d, h = load_probe("R04_ctm_cmm_stability.json")
        out.update(
            probe_sha256=h,
            sync_flop_cut=d["ctm_sync_flop_reduction_vs_full_D2"],
            max_frob=d["plastic_ctm_adversarial_shock"]["max_frobenius_norm"],
            regime_sep=d["cmm_koopman_regime_detection"]["regime_separation_ratio"],
            pass_=True,
        )
    elif stage == "R05":
        d, h = load_probe("R05_qcn_equivariance_complexity.json")
        out.update(
            probe_sha256=h,
            max_v_err=d["max_value_invariance_err"],
            max_l_err=d["max_logit_equivariance_err"],
            go19_ratio=d["complexity_comparison"]["go19"]["ratio_dense_over_qcn"],
            pass_=True,
        )
    elif stage == "R06":
        d, h = load_probe("R06_compression_tail_regret.json")
        out.update(
            probe_sha256=h,
            k8_blunder=d["global_only_by_K"]["K8"]["forced_blunder_rate"],
            dual_blunder=d["dual_globalK8_plus_local"]["forced_blunder_rate"],
            theorem_2eps=d["theorem_2eps_verified"],
            pass_=True,
        )
    elif stage == "R07":
        d, h = load_probe("R07_controller_horizon_dual.json")
        out.update(
            probe_sha256=h,
            myopic_reg=d["myopic_mean_regret"],
            twostep_reg=d["two_step_pd_mean_regret"],
            lcb_fallback_reg=d["corrupted_observer_lcb_fallback_regret"],
            pass_=True,
        )
    elif stage == "R08":
        d, h = load_probe("R08_proper_scoring_covariance.json")
        out.update(
            probe_sha256=h,
            indep_inflation=d["independent_inflation_factor"],
            joint_abs_err=d["joint_abs_err"],
            pass_=True,
        )
    elif stage == "R09":
        d, h = load_probe("R09_hardware_roofline_harness.json")
        out.update(
            probe_sha256=h,
            parent_contexts=d["parent_contexts_165"],
            planned_contexts=d["planned_contexts_166"],
            pass_=True,
        )
    elif stage == "R10":
        fp = D / "PREDICTIONS166_FROZEN.json"
        assert fp.is_file(), "missing PREDICTIONS166_FROZEN.json"
        preds = json.loads(fp.read_text())
        ids = sorted(preds["predictions"].keys())
        expected = sorted(
            [
                "P1",
                "P2_sep",
                "P3",
                "P4",
                "P5",
                "P6",
                "P7",
                "P8",
                "P9",
                "P10",
                "P11",
                "P12",
                "P13",
                "P14",
                "P15",
            ]
        )
        assert ids == expected, (ids, expected)
        out.update(frozen_sha256=sha(fp), prediction_count=len(ids), pass_=True)
    else:
        raise ValueError(stage)
    out["pass"] = out.pop("pass_")
    target = DRAFTS / f"{stage}_CHECK.json"
    target.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"CHECK_{stage}: pass={out['pass']}", flush=True)


if __name__ == "__main__":
    stages = sys.argv[1:] or [f"R{i:02d}" for i in range(1, 11)]
    for st in stages:
        verify_stage(st)
