#!/usr/bin/env python3
"""Independent verifier for Origin166 C09 (Experiment F)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
lf = json.loads((RUN / "exp_f_learning166" / "LEARNING166.json").read_text())
ext = json.loads((RUN / "exp_f_learning166" / "EXTERNAL_DIAG166.json").read_text())

ok = bool(
    lf["i9_zero_teacher"] is True
    and lf["teacher_files_loaded"] == 0
    and len(lf["families"]) == 5
    and len(lf["arms"]) == 4
    and ext["diagnostic_only"] is True
    and ext["never_mixed_into_mathharness_empirical_scores"] is True
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C09",
    i9_zero_teacher=lf["i9_zero_teacher"],
    positions_per_arm_eqpos=lf["equal_position_regime"]["positions_per_arm"],
    p13_macro=lf["equal_position_regime"]["macro_coevol_vs_base"],
    p14_macro=lf["equal_wall_clock_regime"]["qcn_coevol_vs_resnet_base"][
        "macro_score_a"
    ],
    gen2_vs_gen0_macro=lf["equal_wall_clock_regime"]["qcn_coevol_gen2_vs_gen0"][
        "macro_score_a"
    ],
    p13_held=lf["p13_held"],
    p14_held=lf["p14_held"],
    science_gpu_seconds=lf["science_gpu_seconds"],
    science_host_cpu_seconds=lf["science_host_cpu_seconds"],
    external_diagnostic_only=ext["diagnostic_only"],
    **{"pass": ok},
)
(DRAFTS / "C09_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(
    "CHECK_C09:", out["pass"], "P13/P14:", out["p13_held"], out["p14_held"], flush=True
)
assert out["pass"]
