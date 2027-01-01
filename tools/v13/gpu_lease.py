#!/usr/bin/env python3
"""QUARTZ v1.3 GPU lease helper.

Cleanly unloads local on-demand fleet GPU models (e.g., bonsai27 llama-server)
via `ctxc fleet unload`, marks the CTXC GPU workload guard, acquires the shared
CTXC FIFO GPU lock, verifies zero live CUDA compute processes (and optional
low-load <=5% rolling GPU/CPU utilization check), runs the command, and always
releases the lock and workload marker.

Never kills unmanaged user processes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "ctxc/src"))
from ctxc.gpu_queue import GpuLock, GpuQueue  # noqa: E402


def _gpu_compute_apps() -> list[dict[str, str]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
        timeout=10,
    ).strip()
    apps = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            apps.append({"pid": parts[0], "name": parts[1], "mem": parts[2]})
    return apps


def _sample_cpu_busy_pct(
    prev: tuple[int, int] | None,
) -> tuple[float | None, tuple[int, int]]:
    parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in parts[:8]]
    idle = vals[3] + vals[4]
    total = sum(vals)
    if prev is None:
        return None, (idle, total)
    di = idle - prev[0]
    dt = total - prev[1]
    if dt <= 0:
        return None, (idle, total)
    return 100.0 * (1.0 - di / dt), (idle, total)


def _gpu_util_pct() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    return float(out.splitlines()[0].strip())


def _wait_low_load(
    window_s: float = 60.0, max_pct: float = 5.0, max_wait_s: float = 180.0
) -> dict:
    t_start = time.monotonic()
    samples = []
    _, prev = _sample_cpu_busy_pct(None)
    while time.monotonic() - t_start <= max_wait_s:
        time.sleep(2.0)
        cpu_pct, prev = _sample_cpu_busy_pct(prev)
        gpu_pct = _gpu_util_pct()
        now = time.monotonic()
        if cpu_pct is not None:
            samples.append((now, gpu_pct, cpu_pct))
        samples = [s for s in samples if now - s[0] <= window_s]
        if samples and (now - samples[0][0]) >= min(window_s, 58.0):
            avg_gpu = sum(s[1] for s in samples) / len(samples)
            avg_cpu = sum(s[2] for s in samples) / len(samples)
            if avg_gpu <= max_pct and avg_cpu <= max_pct:
                return {
                    "ok": True,
                    "avg_gpu_pct": avg_gpu,
                    "avg_cpu_pct": avg_cpu,
                    "n_samples": len(samples),
                }
    avg_gpu = sum(s[1] for s in samples) / max(1, len(samples))
    avg_cpu = sum(s[2] for s in samples) / max(1, len(samples))
    return {
        "ok": False,
        "avg_gpu_pct": avg_gpu,
        "avg_cpu_pct": avg_cpu,
        "n_samples": len(samples),
    }


def _ctxc(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["ctxc", *args], check=check, capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="job")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--drain-wait", type=int, default=180)
    ap.add_argument("--check-low-load", action="store_true")
    ap.add_argument("--low-load-window", type=float, default=60.0)
    ap.add_argument("--low-load-max-pct", type=float, default=5.0)
    ap.add_argument("--telemetry-out", type=Path)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("missing command after --", file=sys.stderr)
        return 2

    owner = f"quartz-v13-{args.stage}-{os.getpid()}"
    lock = GpuLock()
    _ctxc(["cycle", "gpu-on", owner], check=True)
    telem: dict = {
        "owner": owner,
        "stage": args.stage,
        "cmd": cmd,
        "t_start": time.time(),
    }
    try:
        unload_res = _ctxc(["fleet", "unload"], check=False)
        telem["fleet_unload_rc"] = unload_res.returncode
        telem["fleet_unload_out"] = unload_res.stdout.strip()[:400]

        q = GpuQueue(lock)
        assert q.acquire(timeout=args.timeout), (
            f"GPU FIFO queue timeout after {args.timeout}s"
        )
        telem["t_admitted"] = time.time()

        t_drain = time.monotonic()
        apps = _gpu_compute_apps()
        while apps and (time.monotonic() - t_drain) < args.drain_wait:
            # Retry clean fleet unload once if a managed llama-server is draining
            if any("llama-server" in a["name"] for a in apps):
                _ctxc(["fleet", "unload"], check=False)
            time.sleep(2.0)
            apps = _gpu_compute_apps()
        telem["apps_after_drain"] = apps
        if apps:
            telem["error"] = f"GPU still occupied by compute apps: {apps}"
            if args.telemetry_out:
                args.telemetry_out.write_text(json.dumps(telem, indent=2) + "\n")
            print(telem["error"], file=sys.stderr)
            return 75

        if args.check_low_load:
            ll = _wait_low_load(
                window_s=args.low_load_window, max_pct=args.low_load_max_pct
            )
            telem["low_load_check"] = ll
            if not ll["ok"]:
                telem["error"] = f"low_load check failed: {ll}"
                if args.telemetry_out:
                    args.telemetry_out.write_text(json.dumps(telem, indent=2) + "\n")
                print(telem["error"], file=sys.stderr)
                return 76

        rc = subprocess.call(cmd)
        telem["rc"] = rc
        telem["t_end"] = time.time()
        if args.telemetry_out:
            args.telemetry_out.write_text(json.dumps(telem, indent=2) + "\n")
        return rc
    finally:
        try:
            lock.release()
        except Exception:
            pass
        _ctxc(["cycle", "gpu-off", owner], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
