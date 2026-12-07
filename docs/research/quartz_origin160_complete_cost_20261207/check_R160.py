#!/usr/bin/env python3
"""Origin160 theory-stage checks (R01-R10). usage: check_R160.py STAGE

Each stage function recomputes the numbers its R document reports from recorded files only
(no new experiment) and writes RUN/pending_stage_drafts/STAGE_CHECK.json.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import common160 as C

FAM = lambda l: ("chess" if l.startswith("chess") else "gomoku" if l.startswith("gomoku") or l == "rapfi15"
                 else "go" if l.startswith("go") else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l])
CLOCK_PATH = r"posix_cpu_clock_get|process_cpu_clock_get|thread_group_cputime|task_sched_runtime|entry_SYSRETQ|entry_SYSCALL|do_syscall_64|__x64_sys_clock_gettime|update_curr|update_rq_clock|_copy_to_user|syscall_exit|cputime"


def macro(values):
    fam = {}
    for lane, v in values.items():
        fam.setdefault(FAM(lane), []).append(v)
    return float(np.mean([np.mean(v) for v in fam.values()]))


def r01():
    perf = C.read(C.RUN / "perf160/PERF160.json")
    groups = sorted({g for r in perf["lanes"].values() for g in r["groups"]})
    shares = {lane: {g: r["groups"].get(g, 0.0) / 100 for g in groups} for lane, r in perf["lanes"].items()}
    clock = {}
    for lane, r in perf["lanes"].items():
        clock[lane] = sum(t["percent"] for t in r["top"] if t["space"] == "[k]" and re.search(CLOCK_PATH, t["symbol"])) / 100
    macro_shares = {g: macro({l: s[g] for l, s in shares.items()}) for g in groups}
    evaluator = {l: s.get("features", 0) + s.get("forward", 0) for l, s in shares.items()}
    # Declared removal fractions of the value-identical package V (R01 section 3; checked in C05).
    removal = {"clock_path": 0.9, "history_identity": 0.5, "features": 0.3}
    kappa_clock, kappa_v = {}, {}
    for lane, s in shares.items():
        kappa_clock[lane] = 1 / (1 - removal["clock_path"] * clock[lane])
        f = removal["clock_path"] * clock[lane] + removal["history_identity"] * s.get("history_identity", 0) \
            + removal["features"] * s.get("features", 0)
        kappa_v[lane] = 1 / (1 - f)
    fig = C.read(C.P159 / "FIGDATA159.json")["levels"]
    curve = {w: {int(n): v[0] for n, v in fig[f"({w}, 'F')"].items()} for w in (2, 4, 8, 16, 32)}
    slope = {w: (curve[w][128] - curve[w][32]) / math.log(4) for w in curve}
    transfer = {w: slope[w] * math.log(macro(kappa_v)) for w in curve}
    value = dict(stage="R01", lanes=len(shares), groups=groups, macro_shares=macro_shares,
                 macro_evaluator_share=macro(evaluator), evaluator_share_range=[min(evaluator.values()), max(evaluator.values())],
                 clock_path_share={l: round(v, 4) for l, v in clock.items()}, macro_clock_path_share=macro(clock),
                 clock_path_range=[min(clock.values()), max(clock.values())],
                 removal_fractions=removal, kappa_clock_only={l: round(v, 4) for l, v in kappa_clock.items()},
                 kappa_package_v={l: round(v, 4) for l, v in kappa_v.items()},
                 macro_kappa_clock_only=macro(kappa_clock), macro_kappa_package_v=macro(kappa_v),
                 regret_slope_per_log_n=slope, predicted_equal_cpu_regret_change=transfer,
                 c_iter_us_under_profile={l: round(r["c_iter_ns"] / 1e3, 2) for l, r in perf["lanes"].items()},
                 profile_load_at_end=perf["load_at_end"], profile_native_cpu_seconds=perf["native_cpu_seconds"])
    value["pass"] = bool(all(abs(sum(s.values()) - 1) < 0.05 for s in shares.values()))
    return value


STAGES = {"R01": r01}

if __name__ == "__main__":
    stage = sys.argv[1]
    out = STAGES[stage]()
    C.write(C.RUN / f"pending_stage_drafts/{stage}_CHECK.json", out)
    print(stage + "_CHECK", json.dumps(out)[:2500], flush=True)
