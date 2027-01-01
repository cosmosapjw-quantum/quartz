#!/usr/bin/env python3
"""Independent verifier for Origin166 C02."""

import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[2].parent / "quartz_origin166_coevol_arch_run_20261208"
DRAFTS = RUN / "pending_stage_drafts"
OUT = RUN / "native166"

b = json.loads((OUT / "BUILD_C02_166.json").read_text())
v = json.loads((OUT / "C02_VERIFY166.json").read_text())
bin_sha = hashlib.sha256((OUT / "mcts_demo166").read_bytes()).hexdigest()

ok = bool(
    bin_sha == b["sha256"] == v["binary_sha256"]
    and b["build_exit"] == 0
    and b["unit_test_exit"] == 0
    and b["unit_tests_failed"] == 0
    and b["unit_tests_passed"] >= 15
    and v["othello8_vs_openspiel"]["mismatches"] == 0
    and v["othello8_vs_openspiel"]["games"] == 500
    and v["legacy_v5eb_vs_165"]["mismatches"] == 0
    and v["max_observer_us_per_tick"] < 25.0
)
res = dict(
    schema="origin166_stage_check/v1",
    stage="C02",
    binary_sha256=bin_sha,
    engineering_cpu_s=b["total_engineering_cpu_s"],
    unit_tests_passed=b["unit_tests_passed"],
    othello_mismatches=v["othello8_vs_openspiel"]["mismatches"],
    legacy_v5eb_mismatches=v["legacy_v5eb_vs_165"]["mismatches"],
    max_observer_us_per_tick=v["max_observer_us_per_tick"],
    pass_=ok,
)
res["pass"] = res.pop("pass_")
(DRAFTS / "C02_CHECK.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
print("CHECK_C02:", res["pass"], flush=True)
assert res["pass"]
