#!/usr/bin/env python3
"""QUARTZ v1.3 C08/G01 Controlled Shared-Load Generator (ARENA.md §2).

Components:
1. Two pinned CPU busy-loop worker processes on distinct physical cores (target >=90% CPU time each).
2. One separate-process CUDA FP32 1024x1024 matmul load generator:
   - Reuses fixed GPU buffers (scratch <= 128 MiB).
   - Calibrated standalone with CUDA events for 30s to pick integer matmul count ~1ms/burst.
   - Scheduled on absolute 4ms ticks; skips late ticks without backlog buildup and records misses.
   - Target >=95% scheduled burst issue rate during each shared confirmation round.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.worker_v13 import mlock_resident_pages  # noqa: E402


def _cpu_worker(core_id: int, stop_ev, stats_queue) -> None:
    os.sched_setaffinity(0, {core_id})
    topo = Path(f"/sys/devices/system/cpu/cpu{core_id}/topology")
    physical = [int((topo / k).read_text()) for k in ("physical_package_id", "core_id")]
    mlock_resident_pages(64, include_files=False)
    t0_wall = time.monotonic()
    t0_cpu = time.process_time()
    acc = 0.123456789
    iters = 0
    while not stop_ev.is_set():
        # Pure deterministic FP/int mix on a single physical core without syscalls
        for _ in range(50000):
            acc = (acc * 1.0000001 + 0.31415926) % 1000.0
        iters += 50000
    wall_s = max(1e-9, time.monotonic() - t0_wall)
    cpu_s = time.process_time() - t0_cpu
    stats_queue.put(
        {
            "kind": "cpu",
            "core": core_id,
            "physical": physical,
            "pid": os.getpid(),
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "duty": cpu_s / wall_s,
            "iters": iters,
        }
    )
    stats_queue.close()
    stats_queue.join_thread()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _gpu_worker(
    stop_ev,
    ready_ev,
    stats_queue,
    *,
    n: int = 1024,
    period_ms: float = 4.0,
    burst_target_ms: float = 1.0,
    calibrate_s: float = 30.0,
    fixed_burst_k: int | None = None,
) -> None:
    os.sched_setaffinity(0, {9})
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    a = torch.randn((n, n), dtype=torch.float32, device=device)
    b = torch.randn((n, n), dtype=torch.float32, device=device)
    c = torch.empty((n, n), dtype=torch.float32, device=device)
    # Scratch bytes: 3 * 1024^2 * 4 = 12 MiB (well under 128 MiB cap)
    scratch_mib = (3 * n * n * 4) / (1024 * 1024)
    assert scratch_mib <= 128.0
    # Warmup
    for _ in range(10):
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    mlock_resident_pages(450, include_files=False)

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    if fixed_burst_k is not None:
        k_burst = int(fixed_burst_k)
        cal_ms = None
    else:
        # Calibrate single matmul duration with CUDA events over calibrate_s
        t_cal0 = time.monotonic()
        durs = []
        while (time.monotonic() - t_cal0) < min(calibrate_s, 30.0):
            ev_start.record()
            for _ in range(4):
                torch.mm(a, b, out=c)
            ev_end.record()
            ev_end.synchronize()
            durs.append(ev_start.elapsed_time(ev_end) / 4.0)
        durs.sort()
        med_ms = durs[len(durs) // 2]
        k_burst = max(1, int(round(burst_target_ms / max(0.05, med_ms))))
        cal_ms = {
            "single_mm_median_ms": med_ms,
            "k_burst": k_burst,
            "samples": len(durs),
        }

    period_ns = int(period_ms * 1_000_000)
    epoch = t_next = time.monotonic_ns()
    missing_ranges = []
    ready_ev.set()
    scheduled = 0
    issued = 0
    missed = 0
    lateness_ns = []
    t0_wall = time.monotonic()
    while not stop_ev.is_set():
        now = time.monotonic_ns()
        if now < t_next:
            sleep_s = (t_next - now) / 1e9
            if sleep_s > 0.0002:
                time.sleep(sleep_s - 0.0001)
            continue
        late = now - t_next
        scheduled += 1
        if late >= period_ns:
            missed += 1
            # Jump ahead to avoid backlog buildup
            skip = late // period_ns
            missing_ranges.append([scheduled - 1, scheduled + int(skip)])
            scheduled += int(skip)
            missed += int(skip)
            t_next += (skip + 1) * period_ns
            continue
        lateness_ns.append(late)
        for _ in range(k_burst):
            torch.mm(a, b, out=c)
        torch.cuda.synchronize()
        issued += 1
        t_next += period_ns

    wall_s = max(1e-9, time.monotonic() - t0_wall)
    lateness_ns.sort()
    stats_queue.put(
        {
            "kind": "gpu",
            "n": n,
            "scratch_mib": scratch_mib,
            "k_burst": k_burst,
            "period_ms": period_ms,
            "tf32": False,
            "calibration": cal_ms,
            "wall_s": wall_s,
            "epoch_ns": epoch,
            "missing_ranges": missing_ranges,
            "scheduled": scheduled,
            "issued": issued,
            "missed": missed,
            "issue_rate": issued / max(1, scheduled),
            "lateness_p95_ms": (lateness_ns[int(0.95 * (len(lateness_ns) - 1))] / 1e6)
            if lateness_ns
            else 0.0,
            "lateness_max_ms": (lateness_ns[-1] / 1e6) if lateness_ns else 0.0,
        }
    )
    torch.cuda.synchronize()
    stats_queue.close()
    stats_queue.join_thread()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def calibrate_only(calibrate_s: float = 30.0) -> dict:
    ctx = mp.get_context("spawn")
    stop_ev = ctx.Event()
    ready_ev = ctx.Event()
    q = ctx.Queue()
    p = ctx.Process(
        target=_gpu_worker,
        args=(stop_ev, ready_ev, q),
        kwargs={"calibrate_s": calibrate_s},
    )
    p.start()
    ready_ev.wait(timeout=calibrate_s + 30.0)
    time.sleep(2.0)
    stop_ev.set()
    res = q.get(timeout=15.0)
    p.join(timeout=5.0)
    if p.is_alive():
        p.kill()
        p.join(timeout=5.0)
    return res


def run_shared_load_daemon(
    cores: tuple[int, int], k_burst: int, out_json: Path, ready_flag: Path
) -> int:
    if ready_flag.exists() or out_json.exists() or cores[0] == cores[1] or k_burst <= 0:
        raise ValueError(
            "shared load requires fresh output, two cores and a positive burst"
        )
    ctx = mp.get_context("spawn")
    stop_ev = ctx.Event()
    ready_ev = ctx.Event()
    q = ctx.Queue()

    def _handle(_sig, _frame):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    p_c0 = ctx.Process(target=_cpu_worker, args=(cores[0], stop_ev, q))
    p_c1 = ctx.Process(target=_cpu_worker, args=(cores[1], stop_ev, q))
    p_g = ctx.Process(
        target=_gpu_worker,
        args=(stop_ev, ready_ev, q),
        kwargs={"fixed_burst_k": k_burst},
    )
    for p in (p_c0, p_c1, p_g):
        p.start()
    if not ready_ev.wait(timeout=30.0) or not all(
        p.is_alive() for p in (p_c0, p_c1, p_g)
    ):
        stop_ev.set()
    else:
        tmp = ready_flag.with_suffix(".starting")
        tmp.write_text(json.dumps({"pids": [p_c0.pid, p_c1.pid]}))
        tmp.replace(ready_flag)
    while not stop_ev.is_set():
        if not all(p.is_alive() for p in (p_c0, p_c1, p_g)):
            stop_ev.set()
        time.sleep(0.2)
    stats = []
    for _ in range(3):
        try:
            stats.append(q.get(timeout=15.0))
        except Exception:
            break
    gpu_s = next((s for s in stats if s["kind"] == "gpu"), None)
    cpu_s = [s for s in stats if s["kind"] == "cpu"]
    ok = bool(
        gpu_s
        and gpu_s["issue_rate"] >= 0.95
        and len({tuple(c["physical"]) for c in cpu_s}) == 2
        and all(c["duty"] >= 0.90 for c in cpu_s)
    )
    out_json.write_text(
        json.dumps(
            {"contract_ok": ok, "gpu": gpu_s, "cpu": cpu_s, "cpus": cpu_s}, indent=2
        )
        + "\n"
    )
    for p in (p_c0, p_c1, p_g):
        p.join(timeout=10.0)
        if p.is_alive():
            p.kill()
            p.join(timeout=5.0)
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("calibrate")
    pc.add_argument("--seconds", type=float, default=30.0)
    pc.add_argument("--out", type=Path, required=True)
    pd = sub.add_parser("run")
    pd.add_argument("--cores", nargs=2, type=int, default=[10, 11])
    pd.add_argument("--k-burst", type=int, required=True)
    pd.add_argument("--out", type=Path, required=True)
    pd.add_argument("--ready", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "calibrate":
        res = calibrate_only(args.seconds)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        return 0
    return run_shared_load_daemon(
        (args.cores[0], args.cores[1]), args.k_burst, args.out, args.ready
    )


if __name__ == "__main__":
    raise SystemExit(main())
