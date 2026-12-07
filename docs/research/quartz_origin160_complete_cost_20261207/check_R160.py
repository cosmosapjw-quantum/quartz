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


def r02():
    src = C.ROOT / "src/mcts"
    m152 = (src / "memory152.rs").read_text()
    m153 = (src / "memory153.rs").read_text()
    registry_ops = re.findall(r"self\.children\.(\w+)", m152)
    cpu_readers = {}
    for name in ("memory152.rs", "memory153.rs", "memory154.rs", "memory155.rs", "memory156.rs", "state152.rs"):
        text = (src / name).read_text()
        cpu_readers[name] = [i + 1 for i, line in enumerate(text.splitlines()) if re.search(r"eval\.cpu\b|evaluation\.cpu\b", line)]
    start = m153.index("impl<G: GameState> Evaluator<History152<G>> for Observer153<G>")
    body = m153[start:m153.index("struct Initialized153", start)]
    wrapper_reads = body.count("cpu_ns()")
    journal_guard = "if self.mode.memory() && q.journal.len() < self.capture_limit" in body
    lookup_guard = "let may_lookup = self.mode.memory()" in body
    poll = "fn should_stop(&self, root_visits: u32, _: u64) -> bool { self.poll_at(root_visits, cpu_ns()) }" in (src / "memory154.rs").read_text()
    r1 = C.read(C.RUN / "pending_stage_drafts/R01_CHECK.json") if (C.RUN / "pending_stage_drafts/R01_CHECK.json").exists() \
        else C.read(C.D / "R01_CHECK.json")
    perf = C.read(C.RUN / "perf160/PERF160.json")
    per_read = {}
    for lane, share in r1["clock_path_share"].items():
        it = perf["lanes"][lane]["c_iter_ns"]
        reads = 1 + wrapper_reads * 1.0          # one evaluation per iteration (Origin159 probe: 0.97-1.005; TicTacToe 0.15)
        per_read[lane] = round(share * it / reads, 1)
    value = dict(stage="R02", registry_map_operations=sorted(set(registry_ops)), registry_ops_count=len(registry_ops),
                 evaluation_cpu_readers=cpu_readers, wrapper_clock_reads_per_evaluation=wrapper_reads,
                 stopping_poll_reads_clock_every_iteration=poll, fresh_journal_guarded_by_memory_mode=journal_guard,
                 fresh_lookup_guarded_by_memory_mode=lookup_guard, implied_ns_per_clock_read=per_read,
                 implied_ns_per_clock_read_median=float(np.median(list(per_read.values()))))
    value["pass"] = bool(set(registry_ops) <= {"get", "insert", "capacity"} and journal_guard and lookup_guard and poll
                         and wrapper_reads == 8)
    return value


def deadline_sim(rng, n_budget, sigma, theta, c0=3.0, q=1.0, reps=4000):
    """Per-iteration costs lognormal(median q, sigma); budget B = c0 + n_budget*q (CPU units of q)."""
    B = c0 + n_budget * q
    out = dict(polls=[], iters=[], iters_every=[], overshoot=[], overshoot_every=[])
    mean = q * math.exp(sigma ** 2 / 2)
    for _ in range(reps):
        costs = rng.lognormal(math.log(q), sigma, size=8 * n_budget + 64)
        cum = c0 + np.concatenate([[0.0], np.cumsum(costs)])           # elapsed after i iterations
        # every-iteration polling: stop at first i with cum[i] >= B
        i_every = int(np.argmax(cum >= B))
        # deadline polling: poll at i=0, then after m iterations with m = max(1, floor(theta*(B-e)/qbar))
        i, polls, qbar = 0, 1, mean
        while cum[i] < B:
            m = max(1, int(theta * (B - cum[i]) / qbar))
            j = min(i + m, len(cum) - 1)
            if j > i:
                qbar = max(qbar, (cum[j] - cum[i]) / (j - i))
            i = j
            polls += 1
        out["polls"].append(polls); out["iters"].append(i); out["iters_every"].append(i_every)
        out["overshoot"].append((cum[i] - B) / q); out["overshoot_every"].append((cum[i_every] - B) / q)
    return {k: dict(mean=float(np.mean(v)), p99=float(np.percentile(v, 99)), max=float(np.max(v))) for k, v in out.items()}


def r03():
    rng = np.random.default_rng(160003)
    grid = {}
    for sigma in (0.25, 0.5, 1.0):
        for n in (8, 32, 128, 512):
            grid[f"sigma{sigma}_N{n}"] = deadline_sim(rng, n, sigma, 0.5)
    worst_overshoot_ratio = max(g["overshoot"]["p99"] / max(g["overshoot_every"]["p99"], 1e-9) for g in grid.values())
    value = dict(stage="R03", theta=0.5, simulation=grid, worst_p99_overshoot_ratio_vs_every_iteration=worst_overshoot_ratio,
                 fixed_logical_polls=2,
                 note="costs in units of the median iteration cost q; initialization c0 = 3q; lognormal per-iteration costs")
    value["pass"] = bool(all(g["polls"]["mean"] <= max(12, 0.25 * float(k.split("_N")[1])) for k, g in grid.items()))
    return value


STAGES = {"R01": r01, "R02": r02, "R03": r03}

if __name__ == "__main__":
    stage = sys.argv[1]
    out = STAGES[stage]()
    C.write(C.RUN / f"pending_stage_drafts/{stage}_CHECK.json", out)
    print(stage + "_CHECK", json.dumps(out)[:2500], flush=True)
