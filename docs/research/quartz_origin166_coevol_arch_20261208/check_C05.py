#!/usr/bin/env python3
"""Independent verifier for Origin166 C05 (Experiment C)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
g = json.loads((RUN / "exp_c_gpu_arch166" / "GPU_ARCH166.json").read_text())

ok = bool(
    g["i9_zero_teacher"] is True
    and g["equivariance_7fam"]["pass_"] is True
    and len(g["architectures_shared7"]) == 9
    and (
        RUN / "exp_c_gpu_arch166" / "checkpoints" / "qcn_rt_direct_se_shared7.pt"
    ).is_file()
    and (RUN / "exp_c_gpu_arch166" / "checkpoints" / "resnet_se_shared7.pt").is_file()
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C05",
    p6_held=g["p6_held"],
    p7_held=g["p7_held"],
    p8_held=g["p8_held"],
    max_logit_equivariance_err=g["equivariance_7fam"]["max_logit_equivariance_err"],
    direct_vs_global_p95_rel_reduction=g["diagnostics"][
        "direct_vs_global_p95_rel_reduction"
    ],
    direct_vs_global_forced_err_rel_reduction=g["diagnostics"][
        "direct_vs_global_forced_err_rel_reduction"
    ],
    n225_speedup_vs_dense=g["diagnostics"]["n225_speedup_qcn_over_dense_transformer"],
    science_gpu_seconds=g["science_gpu_seconds"],
    science_host_cpu_seconds=g["science_host_cpu_seconds"],
    pass_=ok,
)
out["pass"] = out.pop("pass_")
(DRAFTS / "C05_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(
    "CHECK_C05:",
    out["pass"],
    "P6/P7/P8:",
    out["p6_held"],
    out["p7_held"],
    out["p8_held"],
    flush=True,
)
assert out["pass"]
