#!/usr/bin/env python3
"""Independent verifier for Origin166 C04 (Experiment B)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
ob = json.loads((RUN / "exp_b_observers166" / "OBSERVERS166.json").read_text())

ok = bool(
    ob["max_rust_parity_err"] < 1e-5
    and ob["max_rust_latency_us"] < 25.0
    and len(ob["lofgo_per_family"]["stat"]) == 7
    and len(ob["joint_test_metrics"]) == 7
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C04",
    best_learned_observer=ob["best_learned_observer"],
    max_rust_parity_err=ob["max_rust_parity_err"],
    max_rust_latency_us=ob["max_rust_latency_us"],
    p4_held=ob["p4_held"],
    p5_held=ob["p5_held"],
    science_gpu_seconds=ob["science_gpu_seconds"],
    science_host_cpu_seconds=ob["science_host_cpu_seconds"],
    pass_=ok,
)
out["pass"] = out.pop("pass_")
(DRAFTS / "C04_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(
    "CHECK_C04:", out["pass"], "P4:", out["p4_held"], "P5:", out["p5_held"], flush=True
)
assert out["pass"]
