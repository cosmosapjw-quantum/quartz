#!/usr/bin/env python3
"""Independent verifier for Origin166 C03 (Experiment A)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
cf = json.loads(
    (RUN / "exp_a_counterfactual166" / "COUNTERFACTUAL166.json").read_text()
)

ok = bool(
    cf["lanes"] == 9
    and len(cf["families"]) == 7
    and cf["total_forks"] >= 2700
    and cf["macro_std_realized_gain"] > 0.01
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C03",
    total_forks=cf["total_forks"],
    families=len(cf["families"]),
    macro_std_realized_gain=cf["macro_std_realized_gain"],
    negative_gain_given_pos_surr_rate=cf["negative_gain_given_pos_surr_rate"],
    p3_held=cf["p3_held"],
    science_cpu_seconds=cf["science_cpu_seconds"],
    pass_=ok,
)
out["pass"] = out.pop("pass_")
(DRAFTS / "C03_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print("CHECK_C03:", out["pass"], "P3:", out["p3_held"], flush=True)
assert out["pass"]
