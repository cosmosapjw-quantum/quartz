#!/usr/bin/env python3
"""Independent verifier for Origin166 C06 (Experiment D)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
d = json.loads((RUN / "exp_d_controllers166" / "CONTROLLERS166.json").read_text())

ok = bool(
    len(d["matchups"]) == 6
    and len(d["exact_regret"]) == 6
    and all(len(v["by_family"]) == 7 for v in d["matchups"].values())
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C06",
    vs_fixed_macro=d["matchups"]["nonmyopic_vs_fixed_v5eb"]["macro_score_a"],
    vs_uncertainty_macro=d["matchups"]["nonmyopic_vs_uncertainty"]["macro_score_a"],
    vs_myopic_macro=d["matchups"]["nonmyopic_vs_myopic_voc"]["macro_score_a"],
    exact_regret_nonmyopic=d["exact_regret"]["nonmyopic_2step_pd"]["mean"],
    exact_regret_fixed=d["exact_regret"]["fixed_v5eb"]["mean"],
    p9_held=d["p9_held"],
    science_cpu_seconds=d["science_cpu_seconds"],
    pass_=ok,
)
out["pass"] = out.pop("pass_")
(DRAFTS / "C06_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print("CHECK_C06:", out["pass"], "P9:", out["p9_held"], flush=True)
assert out["pass"]
