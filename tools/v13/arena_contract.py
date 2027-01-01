"""CLOCK_MONOTONIC shared-load acquisition and offline validation."""

import math
import json
import time
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def real(x):
    return type(x) in (float, int) and math.isfinite(x)


def load_stamp(ready_path: Path) -> dict:
    pids = json.loads(ready_path.read_text())["pids"]
    t0 = time.monotonic_ns()
    # Linux MAKE_PROCESS_CPUCLOCK(pid, CPUCLOCK_SCHED).
    clocks = [time.clock_gettime_ns(((~pid) << 3) | 2) for pid in pids]
    return dict(lo_ns=t0, hi_ns=time.monotonic_ns(), clocks_ns=clocks, pids=pids)


def shared_rounds(report: dict, stamps: list, count: int) -> list:
    """Count GPU ticks scheduled in [start,end). CPU denominator includes stamp overhead."""
    require(report.get("contract_ok") is True, "shared session failed")
    gpu = report["gpu"]
    cpu = sorted(report["cpu"], key=lambda c: c["core"])
    require(
        len(cpu) == 2
        and len({tuple(c["physical"]) for c in cpu}) == 2
        and len({c["pid"] for c in cpu}) == 2,
        "distinct physical cores required",
    )
    require(all(real(c["duty"]) and 0.90 <= c["duty"] <= 1.01 for c in cpu), "CPU duty")
    require(
        type(count) is int and count > 0 and len(stamps) == count,
        "missing round stamps",
    )
    require(
        gpu["period_ms"] == 4
        and gpu["n"] == 1024
        and gpu["tf32"] is False
        and 0 < gpu["scratch_mib"] <= 128
        and type(gpu["k_burst"]) is int
        and gpu["k_burst"] > 0,
        "GPU load configuration",
    )
    epoch, periods, tick = gpu["epoch_ns"], gpu["scheduled"], 4_000_000
    require(type(epoch) is int and type(periods) is int and periods > 0, "GPU timeline")
    missed = gpu["missing_ranges"]
    prior = nmiss = 0
    for start, end in missed:
        require(
            type(start) is type(end) is int and prior <= start < end <= periods,
            "GPU miss ranges",
        )
        nmiss += end - start
        prior = end
    require(
        nmiss == gpu["missed"] == periods - gpu["issued"]
        and 20 * nmiss <= periods
        and math.isclose(gpu["issue_rate"], 1 - nmiss / periods),
        "GPU issue count",
    )
    rows = []
    prev = epoch
    cursor = 0
    for r, (a, b) in enumerate(stamps):
        require(a["pids"] == b["pids"] == [c["pid"] for c in cpu], "wrong CPU workers")
        require(
            prev
            <= a["lo_ns"]
            <= a["hi_ns"]
            < b["lo_ns"]
            <= b["hi_ns"]
            <= epoch + tick * periods,
            "uncovered or overlapping round",
        )
        prev = b["hi_ns"]
        elapsed = b["hi_ns"] - a["lo_ns"]
        deltas = [y - x for x, y in zip(a["clocks_ns"], b["clocks_ns"], strict=True)]
        require(
            len(deltas) == 2
            and all(
                type(d) is int and 90 * elapsed <= 100 * d <= 101 * elapsed
                for d in deltas
            ),
            f"round {r} CPU duty",
        )
        lo = (a["hi_ns"] - epoch + tick - 1) // tick
        hi = (b["lo_ns"] - epoch + tick - 1) // tick
        while cursor < len(missed) and missed[cursor][1] <= lo:
            cursor += 1
        missing = 0
        i = cursor
        while i < len(missed) and missed[i][0] < hi:
            missing += min(hi, missed[i][1]) - max(lo, missed[i][0])
            i += 1
        n = hi - lo
        require(n > 0 and 20 * missing <= n, f"round {r} GPU issue rate")
        rows.append(
            dict(
                round=r,
                begin_ns=a["hi_ns"],
                end_ns=b["lo_ns"],
                duty=[d / elapsed for d in deltas],
                scheduled=n,
                issued=n - missing,
            )
        )
    return rows


def require_load(mode: str, report: dict, n_rounds: int) -> None:
    require(isinstance(report, dict), "missing load report")
    if mode == "low":
        require(
            report.get("ok") is True
            and real(report.get("seconds"))
            and report["seconds"] >= 60,
            "missing or failed 60-second idle check",
        )
        for metric in ("mean_cpu_util_pct", "mean_gpu_util_pct"):
            v = report.get(metric)
            require(real(v) and 0 <= v <= 5, f"invalid idle {metric}")
        return
    require(mode == "shared", "unknown load mode")
    require(
        report.get("rounds")
        == shared_rounds(report, report.get("round_stamps", []), n_rounds),
        "shared round summary mismatch",
    )
