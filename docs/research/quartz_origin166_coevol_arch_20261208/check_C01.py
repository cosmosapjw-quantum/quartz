#!/usr/bin/env python3
"""Independent verifier for Origin166 C01."""

import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
pf = json.loads((RUN / "preflight166" / "PREFLIGHT166.json").read_text())
gc = json.loads((RUN / "preflight166" / "GPU_CONTENTION166.json").read_text())
r10 = json.loads((D / "R10_CHECK.json").read_text())
fsha = hashlib.sha256((D / "PREDICTIONS166_FROZEN.json").read_bytes()).hexdigest()

ok = bool(
    pf.get("pass_") is True
    and pf["simd_flags"]["avx2"]
    and pf["simd_flags"]["fma"]
    and pf["openspiel_othello_available"] is True
    and pf["parent_baseline_repro_ok"] is True
    and fsha == r10["frozen_sha256"]
    and gc["peak_vram_reserved_mib"] <= 4096.0
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C01",
    pass_=ok,
    frozen_predictions_sha256=fsha,
    peak_vram_reserved_mib=gc["peak_vram_reserved_mib"],
    bs32_standalone_ms=gc["standalone"]["bs32"]["median_ms"],
    bs32_concurrent_p99_ms=gc["concurrent_with_bg_training"]["bs32"]["p99_ms"],
    gpu_seconds=gc["gpu_seconds"],
    host_cpu_seconds=pf["host_cpu_seconds"],
)
out["pass"] = out.pop("pass_")
(DRAFTS / "C01_CHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print("CHECK_C01:", out["pass"], flush=True)
assert out["pass"]
