#!/usr/bin/env python3
"""Independent verifier for Origin166 C07 (Experiment E)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
e = json.loads((RUN / "exp_e_factorial166" / "FACTORIAL166.json").read_text())

ok = bool(
    len(e["cells"]) == 8
    and len(e["cells"]["111_full_coevol"]["by_family"]) == 7
    and len(e["lofgo_zeroshot_coevol"]["by_family"]) == 7
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C07",
    full_coevol_macro=e["cells"]["111_full_coevol"]["macro_score"],
    full_coevol_worst_family=e["cells"]["111_full_coevol"]["worst_family"],
    lofgo_zeroshot_macro=e["lofgo_zeroshot_coevol"]["macro_score"],
    factorial_effects=e["factorial_effects"],
    peak_vram_mib=e["telemetry_111"]["peak_vram_mib_observed"],
    p10_held=e["p10_held"],
    p11_held=e["p11_held"],
    science_cpu_seconds=e["science_cpu_seconds"],
    pass_=ok,
)
out["pass"] = out.pop("pass_")
(DRAFTS / "C07_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(
    "CHECK_C07:", out["pass"], "P10/P11:", out["p10_held"], out["p11_held"], flush=True
)
assert out["pass"]
