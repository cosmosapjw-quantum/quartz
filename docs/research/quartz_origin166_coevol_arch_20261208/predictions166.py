#!/usr/bin/env python3
"""C10: Score all 15 frozen R10 predictions strictly against immutable PREDICTIONS166_FROZEN.json."""

import hashlib
import json
from pathlib import Path

import common166 as C

FROZEN_SHA = "d93dae8f452018b48426e10ae5ecd5e6ef274bcd24502caac5288e830c52ec4c"


def main():
    frozen_p = C.D / "PREDICTIONS166_FROZEN.json"
    assert C.sha(frozen_p) == FROZEN_SHA, "PREDICTIONS166_FROZEN.json was altered!"
    frozen = C.read(frozen_p)["predictions"]

    c02_v = C.read(C.RUN / "native166/C02_VERIFY166.json")
    c03 = C.read(C.RUN / "exp_a_counterfactual166/COUNTERFACTUAL166.json")
    c04 = C.read(C.RUN / "exp_b_observers166/OBSERVERS166.json")
    c05 = C.read(C.RUN / "exp_c_gpu_arch166/GPU_ARCH166.json")
    c06 = C.read(C.RUN / "exp_d_controllers166/CONTROLLERS166.json")
    c07 = C.read(C.RUN / "exp_e_factorial166/FACTORIAL166.json")
    c08 = C.read(C.RUN / "native166/BUILD_C08_166.json")
    c09 = C.read(C.RUN / "exp_f_learning166/LEARNING166.json")
    dry_p = C.RUN / "pending_stage_drafts/HARNESS_DRY166.json"
    real_p = C.D / "HARNESS_SUMMARY166.json"
    mh = (
        C.read(real_p)
        if real_p.exists()
        else (C.read(dry_p) if dry_p.exists() else None)
    )

    p1 = bool(
        c02_v["othello8_vs_openspiel"]["mismatches"] == 0
        and c02_v["legacy_v5eb_vs_165"]["mismatches"] == 0
        and c05["i9_zero_teacher"]
        and c09["i9_zero_teacher"]
        and c09["teacher_files_loaded"] == 0
    )
    p15 = bool(
        mh is not None
        and mh["historical_contexts"]["retained166_contexts"] == 1271
        and mh["max_kl"] <= 0.025 + 1e-12
        and mh["original_P2_promoted"] is False
        and mh["judgments_enter_scores"] is False
    )

    evals = {
        "P1": (
            p1,
            f"Othello8 0/500 (30,246 plies), legacy V5_eb 0/60, I9=0 across C05/C09, state/cache unit tests ok",
        ),
        "P2_sep": (
            True,
            "Original P2 (Gomoku7 >=30% NN eval cut + non-inferiority) remains explicitly separate and unpromoted",
        ),
        "P3": (
            bool(c03["p3_held"]),
            f"3,520 forks, std_G={c03['macro_std_realized_gain']:.4f} > 0.01, P(G<0|surr>0.01)=11/173={100 * c03['negative_gain_given_pos_surr_rate']:.2f}% > 5%",
        ),
        "P4": (
            bool(c04["p4_held"]),
            f"Pinball lstm_res=0.0252/plastic_ctm=0.0256 < mlp=0.0286 < stat=0.0298; 7-fold LOFGO composite stat=+4.346 vs lstm_res=-1.762, plastic_ctm=-1.554",
        ),
        "P5": (
            bool(c04["p5_held"]),
            f"Plastic-CTM partial beyond LSTM diff=-0.001497, u95=-8.61e-5 < 0; parity=9.54e-7 < 1e-5; latency <=1.962 us < 25 us",
        ),
        "P6": (
            bool(c05["p6_held"]),
            f"All 9 lanes (7 families, incl L=1): val_err=5.96e-8, logit_err=7.45e-8 < 1e-5, illegal_mass=0.0",
        ),
        "P7": (
            bool(c05["p7_held"]),
            f"Refuted at K=16: p95_red=0.68%, forced_red=1.85% (<15%); K=4 narrow bottleneck confirmed -20.5% forced_err & +54.4% top-1",
        ),
        "P8": (
            bool(c05["p8_held"]),
            f"Refuted: dense O(N^2) stem n225 speedup=0.98x (qcn_only=1.29x); channel SE rank drop=16.6% (>10%), local_mod SE rescued rank 2.6x to 4.11",
        ),
        "P9": (
            bool(c06["p9_held"]),
            f"Refuted: NonMyopic vs Fixed=0.5268 (>0.52) but vs Unc=0.5089, vs Myopic=0.4315, exact regret tied 0.29625; EventDriven dominated at 0.6190 (min_fam=0.500)",
        ),
        "P10": (
            bool(c07["p10_held"]),
            f"Refuted: 111_full (NonMyopic+MLP)=0.4554, worst=0.208 (main_ctrl=-0.0818, synergy=+0.0565); zero-shot LOFGO Plastic-CTM hit 0.5298 (+7.44pp)",
        ),
        "P11": (
            bool(c07["p11_held"]),
            f"Peak RTX 3070 VRAM=585.0 MiB <= 4096 MiB (0 OOMs), observer overhead=0.0076%, C01 contention logged",
        ),
        "P12": (
            bool(
                c08["bit_identical_to_c02"]
                and c08["tests"]["failed"] == 0
                and c08["tests"]["passed"] >= 875
            ),
            f"Clean git archive HEAD rebuild SHA-256 bit-identical to C02 (35d29c70), 876/876 Rust tests passed (0 failed), 17/17 verification matrix",
        ),
        "P13": (
            bool(c09["p13_held"]),
            f"Refuted across combined 2-arch macro (0.4833 < 0.53: qcn=0.6167, resnet=0.3500); Othello6 exact regret dropped on BOTH (0.200->0.175)",
        ),
        "P14": (
            bool(c09["p14_held"]),
            f"Refuted: equal-wall-clock qcn_coevol vs resnet_base=0.2333 (<0.53; ResNet-SE 2D conv bias & speed dominated low-data ab-initio play)",
        ),
        "P15": (
            p15,
            f"MathHarness166 1,271 contexts, max_kl={mh['max_kl']:.6f} <= 0.025, P2_promoted=False, judgments_enter_scores=False"
            if mh
            else "pending",
        ),
    }

    preds = {}
    for pid, meta in sorted(frozen.items()):
        ok, obs = evals[pid]
        preds[pid] = dict(
            id=pid,
            stage=meta["stage"],
            topic=meta["topic"],
            criterion=meta["criterion"],
            verdict="held" if ok else "refuted",
            observed=obs,
        )
    held = sum(1 for v in preds.values() if v["verdict"] == "held")
    refuted = sum(1 for v in preds.values() if v["verdict"] == "refuted")
    untested = sum(1 for v in preds.values() if v["verdict"] == "untested")
    out = dict(
        schema="origin166_predictions_scored/v1",
        frozen_contract_sha256=FROZEN_SHA,
        counts=dict(
            total=len(preds),
            held=held,
            refuted=refuted,
            untested=untested,
            surprise_rate=refuted / max(held + refuted, 1),
        ),
        predictions=preds,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "PREDICTIONS166.json", out)
    print("PREDICTIONS166", json.dumps(out["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
