#!/usr/bin/env python3
"""External pretrained Rapfi mix9svq best-action reference for sealed freestyle15 roots.

2025 release executable and neural/classical weights are kept OUTSIDE the Git
artifact. Piskvork rule0 results are finite-budget alpha-beta teacher actions,
not exact minimax, and must NEVER enter live QUARTZ MCTS root control.
"""

from __future__ import annotations
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, os, re, select, subprocess, time

EXPECTED_WEIGHT = {
    0: "mix9svqfreestyle_bsmix.bin.lz4",
    1: "mix9svqstandard_bs15.bin.lz4",
    4: "mix9svqrenju_bs15_black.bin.lz4",
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def protocol_for_history(history, budget_ms, rule):
    if rule not in (0, 1, 4) or not 100 <= budget_ms <= 20000:
        raise ValueError("unfrozen rule or invalid teacher budget")
    if (
        not isinstance(history, list)
        or len(history) >= 225
        or len(set(history)) != len(history)
        or any(type(a) != int or a < 0 or a >= 225 for a in history)
    ):
        raise ValueError("bad source sequential 15x15 history")
    lines = ["START 15", f"INFO rule {rule}", f"INFO timeout_turn {budget_ms}", "BOARD"]
    for i, a in enumerate(history):
        lines.append(f"{a % 15},{a // 15},{1 if i % 2 == 0 else 2}")
    return "\n".join(lines + ["DONE"]) + "\n"


def parse_move_and_model(stdout, rule):
    if rule not in EXPECTED_WEIGHT:
        raise ValueError("invalid rule variant")
    errors = [s for s in stdout.splitlines() if s.startswith("ERROR")]
    if errors:
        raise ValueError("Rapfi signalled error: " + ";".join(errors))
    match = re.findall(r"(?m)^([0-9]{1,2}),([0-9]{1,2})\s*$", stdout)
    if not match:
        raise ValueError("no completed Piskvork move")
    x, y = map(int, match[-1])
    if not (0 <= x < 15 and 0 <= y < 15):
        raise ValueError("off-board reference")
    expected = EXPECTED_WEIGHT[rule]
    return {
        "xy": [x, y],
        "flat_action": y * 15 + x,
        "compatible_weight_reported": f"load weight from {expected}" in stdout,
        "saw_loaded_nnue": ("mix9svq nnue: load weight from" in stdout),
        "loaded_expected_weight_name": expected,
        "engine_error_messages": [],
    }


def query_one(exe, root, history, rule, budget_ms, hard_deadline_s=15):
    wire = protocol_for_history(history, budget_ms, rule)
    proc = subprocess.Popen(
        [str(exe)],
        cwd=root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        start_new_session=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    began = time.perf_counter()
    output = b""
    status = "TIMEOUT"
    try:
        proc.stdin.write(wire.encode())
        proc.stdin.flush()
        while time.perf_counter() - began < hard_deadline_s:
            if proc.poll() is not None:
                break
            ready, _, _ = select.select([proc.stdout], [], [], 0.6)
            if not ready:
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            output += chunk
            if len(output) > 250000:
                status = "TOO_MUCH_OUTPUT"
                break
            if re.search(rb"(^|\n)[0-9]{1,2},[0-9]{1,2}\r?\n", output):
                status = "OK"
                break
        stdout = output.decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - began) * 1000
        if status == "OK":
            try:
                parsed = parse_move_and_model(stdout, rule)
                if parsed["flat_action"] in history:
                    raise ValueError("Rapfi selected an already occupied cell")
                if not parsed["compatible_weight_reported"]:
                    raise ValueError("loaded NNUE weight identity missing from output")
            except ValueError as exc:
                return {
                    "status": "INVALID_ENGINE_OUTPUT",
                    "error": str(exc),
                    "elapsed_wall_ms": elapsed_ms,
                    "stdout_prefix": stdout[:3500],
                }
            return {
                "status": "OK",
                "elapsed_wall_ms": elapsed_ms,
                "wall_budget_requested_ms": budget_ms,
                "stdout_prefix": stdout[:3500],
                **parsed,
            }
        return {
            "status": status
            if status != "TIMEOUT" or proc.poll() is None
            else "EXIT_BEFORE_MOVE",
            "elapsed_wall_ms": elapsed_ms,
            "stdout_prefix": stdout[:3500],
            "exitcode_before_end": proc.poll(),
        }
    finally:
        try:
            proc.stdin.write(b"END\n")
            proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
