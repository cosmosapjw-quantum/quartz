#!/usr/bin/env python3
"""G_PROD_04 HardBudget(8000 us) latency for v1.1.0, in both budget scopes.

Same protocol as tools/quartz174/parity.py::run_serial_gpu_8ms_server_bench (live GPU evaluator
served from this process over a Unix socket, quartz_prod and fixed alternating, serial queries,
2 warm-up moves per lane) with three changes: the binary and assets are given explicitly, every
lane runs once with budget_scope="search" (the v1.0.1 meaning) and once with
budget_scope="request", and the server-side request time (`request_wall_ms`) is recorded beside
the search time and the client end-to-end time.

usage: latency110.py <out.json> <mcts_demo> <checkpoint.pt> <observer dir> [openings] [reserve_us]
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

OUT, BIN, CKPT, OBS_DIR = (Path(a) for a in sys.argv[1:5])
N_OPEN = int(sys.argv[5]) if len(sys.argv) > 5 else 4
RESERVE = int(sys.argv[6]) if len(sys.argv) > 6 else None
os.environ["QUARTZ174_BIN"] = str(BIN)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tools.quartz174.parity import (  # noqa: E402
    ALL_LANES,
    DEFAULT_BATCH_TIERS_173,
    FAMILY,
    GAME_NAME_FOR_SERVER,
    PersistentServer174,
    SocketGpuServer174,
    digest,
    held,
    load_checkpoint_file,
    make_worker173,
)


def pct(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


def run_lane(net, ckpt_sha: str, key: int, idx: int, lane: str) -> dict:
    obs = OBS_DIR / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    items = held(lane)
    worker = make_worker173(net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173)
    out = {}
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        sock = str(Path(td) / "eval110.sock")
        gc.collect()
        gc.disable()
        gpu = SocketGpuServer174(
            worker, sock, key, ckpt_sha, bin_in=True, bin_out=True, vectorized=True
        )
        srv = PersistentServer174(
            BIN,
            env={
                "Q170_CACHE_FAST": "1",
                "QUARTZ174_REQUIRE_EVALUATOR": "1",
                "QUARTZ173_PROD": "1",
            },
        )
        try:
            cfg, _ = srv.send(
                {
                    "cmd": "configure_prod",
                    "lane": lane,
                    "gpu_spec": f"bin_io_fast_unix:{sock}",
                    "evaluator_path": str(CKPT),
                    "observer_path": str(obs),
                    "require_evaluator": True,
                    "clear_cache": True,
                }
            )
            assert (
                cfg.get("configured") is True
                and cfg.get("evaluator_sha256") == ckpt_sha
            ), cfg
            ops, _ = srv.send(
                {
                    "cmd": "sample_openings",
                    "lane": lane,
                    "n_pairs": N_OPEN,
                    "seed": 1740460 + idx,
                }
            )
            openings = ops["openings"][:N_OPEN]
            game = GAME_NAME_FOR_SERVER[lane]
            for _ in range(2):
                srv.send(
                    {
                        "cmd": "move",
                        "game": game,
                        "moves": openings[0]["moves"],
                        "controller_mode": "quartz_prod",
                        "budget_us": 8000,
                        "hard_budget": True,
                        "seed": 1740000 + idx,
                    }
                )
            for scope in ("search", "request"):
                rec = {
                    "search_ms": [],
                    "e2e_ms": [],
                    "request_ms": [],
                    "search_budget_us": [],
                    "block0_overruns": 0,
                    "search_deadline_miss": 0,
                    "request_deadline_miss": 0,
                    "first2_search_ms": [],
                    "first2_e2e_ms": [],
                }
                for oi, op in enumerate(openings):
                    srv.send({"cmd": "configure_prod", "clear_cache": True})
                    moves = list(op["moves"])
                    for step in range(12):
                        req = {
                            "cmd": "move",
                            "game": game,
                            "moves": moves,
                            "controller_mode": "quartz_prod"
                            if step % 2 == 0
                            else "fixed",
                            "budget_us": 8000,
                            "hard_budget": True,
                            "seed": 1740470 + idx * 100 + oi * 20 + step,
                            "budget_scope": scope,
                        }
                        if scope == "request" and RESERVE is not None:
                            req["budget_reserve_us"] = RESERVE
                        resp, ipc_ms = srv.send(req)
                        if "error" in resp:
                            assert resp.get("error_code") == "terminal_state", resp
                            break
                        assert (
                            resp.get("evaluator_sha256") == ckpt_sha
                            and resp["budget_scope"] == scope
                        )
                        rec["search_ms"].append(float(resp["wall_ms"]))
                        rec["e2e_ms"].append(float(ipc_ms))
                        rec["request_ms"].append(float(resp["request_wall_ms"]))
                        rec["search_budget_us"].append(int(resp["search_budget_us"]))
                        if oi < 2:
                            rec["first2_search_ms"].append(float(resp["wall_ms"]))
                            rec["first2_e2e_ms"].append(float(ipc_ms))
                        rec["block0_overruns"] += bool(resp.get("block0_overrun"))
                        rec["search_deadline_miss"] += bool(resp.get("deadline_miss"))
                        rec["request_deadline_miss"] += bool(
                            resp.get("request_deadline_miss")
                        )
                        if resp.get("next_is_terminal"):
                            break
                        moves.append(
                            resp["move_str"]
                            if lane == "chess"
                            else int(resp["chosen_idx"])
                        )
                out[scope] = {
                    "queries": len(rec["search_ms"]),
                    "search_wall": pct(rec["search_ms"]),
                    "request_wall": pct(rec["request_ms"]),
                    "client_e2e": pct(rec["e2e_ms"]),
                    "first2_openings_search_wall": pct(rec["first2_search_ms"]),
                    "first2_openings_client_e2e": pct(rec["first2_e2e_ms"]),
                    "search_budget_us_min": min(rec["search_budget_us"])
                    if rec["search_budget_us"]
                    else None,
                    "gt8ms_search": int(sum(x > 8.0 for x in rec["search_ms"])),
                    "gt8ms_request": int(sum(x > 8.0 for x in rec["request_ms"])),
                    "gt8ms_e2e": int(sum(x > 8.0 for x in rec["e2e_ms"])),
                    "gt12ms_any": int(
                        sum(
                            max(a, b, c) > 12.0
                            for a, b, c in zip(
                                rec["search_ms"], rec["request_ms"], rec["e2e_ms"]
                            )
                        )
                    ),
                    "block0_overruns": rec["block0_overruns"],
                    "search_deadline_miss": rec["search_deadline_miss"],
                    "request_deadline_miss": rec["request_deadline_miss"],
                    "raw": {k: rec[k] for k in ("search_ms", "request_ms", "e2e_ms")},
                }
        finally:
            srv.close()
            gpu.close()
            gc.enable()
            gc.collect()
    del worker
    return out


def main() -> None:
    torch.cuda.reset_peak_memory_stats()
    net, ckpt_sha, key = load_checkpoint_file(CKPT)
    assert ckpt_sha == digest(CKPT)
    t0 = time.time()
    lanes = {}
    with torch.inference_mode():
        for idx, lane in enumerate(ALL_LANES):
            lanes[lane] = run_lane(net, ckpt_sha, key, idx, lane)
            s, r = lanes[lane]["search"], lanes[lane]["request"]
            print(
                lane,
                "search p95",
                round(s["search_wall"]["p95_ms"], 3),
                "e2e p95",
                round(s["client_e2e"]["p95_ms"], 3),
                "| request: req p95",
                round(r["request_wall"]["p95_ms"], 3),
                "e2e p95",
                round(r["client_e2e"]["p95_ms"], 3),
                flush=True,
            )
    summ = {}
    for scope in ("search", "request"):
        summ[scope] = {
            "queries": sum(v[scope]["queries"] for v in lanes.values()),
            "search_wall_p95_ms_max": max(
                v[scope]["search_wall"]["p95_ms"] for v in lanes.values()
            ),
            "request_wall_p95_ms_max": max(
                v[scope]["request_wall"]["p95_ms"] for v in lanes.values()
            ),
            "client_e2e_p95_ms_max": max(
                v[scope]["client_e2e"]["p95_ms"] for v in lanes.values()
            ),
            "client_e2e_max_ms": max(
                v[scope]["client_e2e"]["max_ms"] for v in lanes.values()
            ),
            "gt12ms_any": sum(v[scope]["gt12ms_any"] for v in lanes.values()),
            "block0_overruns": sum(v[scope]["block0_overruns"] for v in lanes.values()),
        }
    report = {
        "schema": "quartz_v110_latency/1",
        "binary": {"path": str(BIN), "sha256": digest(BIN)},
        "checkpoint": {"path": str(CKPT), "sha256": ckpt_sha},
        "openings_per_lane": N_OPEN,
        "reserve_us_override": RESERVE,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_mib_torch": torch.cuda.max_memory_allocated() / 2**20,
        "lanes": lanes,
        "summary": summ,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
