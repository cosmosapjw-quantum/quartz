#!/usr/bin/env python3
"""Independent checks of the Origin161 theory stages (R01-R10). Each function recomputes its
numbers from recorded files and writes RUN/pending_stage_drafts/<STAGE>_CHECK.json.
usage: check_R161.py R01 [R02 ...]
"""
import json
import math
import sys

import numpy as np

import common161 as C


def r01():
    """Resume identities, V-on profile completeness and the frozen judgment rubric."""
    ids = {
        "parent_head_is_merge_base": C.git("merge-base", C.PARENT, "HEAD") == C.PARENT,
        "remote_parent_head": C.git("ls-remote", "origin", "refs/heads/research/quartz-origin160-complete-cost-20261207").split()[0] == C.PARENT,
        "final_attestation160": C.sha(C.P160 / "FINAL_ATTESTATION160.json") == "99050d959d6404d37779b33766100ad396dfaaf3c879e6bf9dc85632525ac70b",
        "mathharness160": C.sha(C.P160 / "MATHHARNESS160.json") == C.PARENT_HARNESS_SHA,
        "base161_written": (C.BACKUP / "BASE161.json").exists(),
    }
    restore = C.read(C.PARENT_BACKUP / "RESTORE160_FINAL_ATTESTATION.json")
    ids["parent_final_restore"] = bool(restore["head_matches"] and not restore["raw_failures"] and restore["all_prior_heads_covered"])
    package = C.read(C.PARENT_BACKUP / "PACKAGE160.json")
    ids["parent_package_verified"] = package["verify_offline"]["exit_code"] == 0
    perf = C.read(C.RUN / "perf161" / "PERF161.json")
    summ = C.read(C.RUN / "perf161" / "PERFSUM161.json")
    lane_sums = {l: sum(r["groups"].values()) for l, r in perf["lanes"].items()}
    checks = dict(ids, lanes=len(perf["lanes"]) == 23,
                  shares_cover_profile=all(85.0 <= s <= 100.5 for s in lane_sums.values()),
                  v_on_switch=perf.get("switches") == {"QUARTZ160_V": "1"})
    top = list(summ["shares_v_on"].items())[:7]
    memory = summ["shares_v_on"].get("allocation", 0) + summ["shares_v_on"].get("kernel", 0)
    rubric = C.JUDGMENT_CODES
    value = dict(stage="R01", checks=checks, top_shares_v_on=top, memory_share_allocation_plus_kernel=memory,
                 shares_v_off_origin160=list(summ["shares_v_off_origin160"].items())[:7],
                 lane_share_sums=dict(min=min(lane_sums.values()), max=max(lane_sums.values())),
                 profile_native_cpu_seconds=perf["native_cpu_seconds"], rubric_codes=rubric)
    value["pass"] = bool(all(checks.values()))
    return value


STAGES = dict(R01=r01)

if __name__ == "__main__":
    for stage in sys.argv[1:]:
        out = STAGES[stage.upper()]()
        C.write(C.RUN / f"pending_stage_drafts/{stage.upper()}_CHECK.json", out)
        print(stage.upper() + "_CHECK", json.dumps(dict(passed=out["pass"], checks=out["checks"]))[:1500], flush=True)
