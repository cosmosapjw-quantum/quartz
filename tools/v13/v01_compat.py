#!/usr/bin/env python3
"""QUARTZ v1.3 V01 Clean RC Re-Execution (`C06`-`C07`, `D03`, `G_PROD_04` search 8ms, Search-Scope Arena).

Runs strictly on the frozen F01 RC binary without touching the sealed `G01` P8 confirmation opening pool.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
from tools.v13 import rec_io  # noqa: E402

ATTEMPT_V01 = int(
    os.environ.get("QUARTZ_V01_ATTEMPT", str(rec_io.next_free_attempt("V01", 16)))
)
EXT_V01 = Path(
    f"/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/V01_a{ATTEMPT_V01}"
)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_adapter import PairedArenaSession  # noqa: E402
from tools.v13.client_v13 import PersistentServerV13  # noqa: E402
from tools.v13.worker_v13 import (
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServerV13,
    SubprocessMultiLaneWorkerV13,
    load_checkpoint_file,
    load_sample_item,
    make_worker173,
    mlock_resident_pages,
    munlockall_best_effort,
    sha256_file,
)  # noqa: E402

ALL_LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
FAM_MAP = {
    "tictactoe": "tictactoe",
    "othello6": "othello",
    "othello8": "othello",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "gomoku7": "gomoku",
    "gomoku15_omok": "gomoku",
    "go9_cn": "go",
}


def _pct95(vals: list[float]) -> float:
    return (
        statistics.quantiles(vals, n=100, method="inclusive")[94]
        if len(vals) >= 2
        else vals[0]
    )


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13.recovery import gate

    active = gate("V01")
    t0 = time.time()
    out_dir = RUN / f"attempt-{ATTEMPT_V01}/V01"
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    EXT_V01.mkdir(parents=True, exist_ok=True)
    from tools.v13 import rec_io

    rec_io.ensure_hdd_dirs()
    nvme_stage = rec_io.HDD_TMP / f"v01_a{ATTEMPT_V01}_stage"
    if nvme_stage.exists():
        shutil.rmtree(nvme_stage)
    nvme_stage.mkdir(parents=True, exist_ok=True)

    freeze = json.loads((active["F01"] / "freeze.json").read_text())
    rc_bin = RUN / "bins/rc-v13"
    v12_bin = RUN12 / "bins/rc-v12"
    assert sha256_file(rc_bin) == freeze["rc_binary_sha256"]
    ckpt = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    ckpt_g2 = ASSETS / "models/fit174_gen2_s1941_mean.pt"
    bank = json.loads(
        (
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw")
            / freeze["opening_bank_filename"]
        ).read_text()
    )["bank"]["v01_search"]

    # 1. Re-run D03 fault matrix on frozen RC binary into isolated V01/raw/d03_recheck (never overwrite sealed D03!)
    d03_recheck_dir = raw / "d03_recheck"
    sp.run(
        [str(SRC / "venv/bin/python"), "-B", str(SRC / "tools/v13/d03_faults.py")],
        env=dict(
            os.environ,
            QUARTZ_V13_BIN=str(rc_bin),
            QUARTZ_D03_OUT_DIR=str(d03_recheck_dir),
        ),
        check=True,
    )
    d03 = json.loads((d03_recheck_dir / "faults.json").read_text())
    assert d03["all_ok"] is True and d03["binary_sha256"] == freeze["rc_binary_sha256"]

    # Confirm C06 and C07 already verified the exact frozen RC binary SHA-256
    c06_reg = json.loads((active["C06"] / "regression.json").read_text())
    c07_par = json.loads((active["C07"] / "parity.json").read_text())
    assert c06_reg["binary_sha256"] == freeze["rc_binary_sha256"], (
        "C06 binary != F01 RC"
    )
    assert c07_par["binary_sha256"] == freeze["rc_binary_sha256"], (
        "C07 binary != F01 RC"
    )

    # Politely wait using general external CPU/RAM/PSI/GPU predicate before G_PROD_04 latency check
    def _external_busy() -> bool:
        my_pid = os.getpid()
        sum_ge25 = 0.0
        try:
            ps_out = sp.check_output(
                ["ps", "-eo", "pid,comm,pcpu", "--no-headers"], text=True
            )
            for ln in ps_out.splitlines():
                parts = ln.split()
                if len(parts) != 3:
                    continue
                pid, comm, pcpu = int(parts[0]), parts[1], float(parts[2])
                if pid == my_pid or comm in ("ps", "cogweave-hook") or pcpu < 25.0:
                    continue
                try:
                    cmd = (
                        Path(f"/proc/{pid}/cmdline")
                        .read_bytes()
                        .replace(b"\x00", b" ")
                        .decode("utf-8", errors="ignore")
                    )
                except OSError:
                    continue
                if (
                    "/quartz_v13_20261220" in cmd
                    or "/quartz_v12_convergence_20261215_run/bins/rc-v12" in cmd
                ):
                    continue
                if pcpu >= 65.0:
                    return True
                sum_ge25 += pcpu
                if sum_ge25 >= 100.0:
                    return True
        except Exception:
            pass
        avail_mib = (
            next(
                int(x.split()[1])
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            )
            // 1024
        )
        if avail_mib < 13000:
            return True
        for kind, thr in (("io", 1.5), ("memory", 1.0)):
            try:
                for ln in Path(f"/proc/pressure/{kind}").read_text().splitlines():
                    if ln.startswith("full "):
                        for tok in ln.split():
                            if (
                                tok.startswith("avg60=")
                                and float(tok.split("=", 1)[1]) >= thr
                            ):
                                return True
            except OSError:
                pass
        return False

    for _w in range(90):
        if not _external_busy():
            break
        if _w == 0:
            print(
                "[V01] waiting politely for external heavy CPU/RAM/PSI burst to finish...",
                flush=True,
            )
        time.sleep(20.0)

    # 2. G_PROD_04 standard `budget_scope="search"`, `budget_us=8000` latency & VRAM benchmark across 9 lanes
    torch.cuda.reset_peak_memory_stats()
    net, ckpt_sha, key = load_checkpoint_file(ckpt)
    mlock_resident_pages(2050)
    search_lane_p95 = {}
    search_gt12 = 0
    search_block0 = 0
    search_total_q = 0
    search_req_p = nvme_stage / "search_requests.jsonl.gz"
    try:
        with gzip.open(search_req_p, "wt", encoding="utf-8", compresslevel=1) as srf:
            for li, lane in enumerate(ALL_LANES):
                obs = (
                    ASSETS
                    / "observers"
                    / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
                )
                worker = make_worker173(
                    net,
                    lane,
                    load_sample_item(lane),
                    batch_tiers=DEFAULT_BATCH_TIERS_173,
                )
                with tempfile.TemporaryDirectory(prefix=f"v01_s_{lane}_") as td:
                    sock = str(Path(td) / "g.sock")
                    gs = SocketGpuServerV13(
                        worker, sock, key, ckpt_sha, protocol_mode="v13"
                    )
                    srv = PersistentServerV13(
                        rc_bin, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"}
                    )
                    try:
                        srv.send(
                            {
                                "cmd": "configure_prod",
                                "lane": lane,
                                "gpu_spec": f"bin_io_fast_unix:{sock}",
                                "evaluator_path": str(ckpt),
                                "observer_path": str(obs),
                                "require_evaluator": True,
                                "clear_cache": True,
                            }
                        )
                        # Warmup 8
                        for w in range(8):
                            srv.send({"cmd": "configure_prod", "clear_cache": True})
                            srv.send(
                                {
                                    "cmd": "move",
                                    "game": lane,
                                    "moves": [],
                                    "controller_mode": "quartz_prod",
                                    "budget_scope": "search",
                                    "budget_us": 8000,
                                    "hard_budget": True,
                                    "require_evaluator": True,
                                    "seed": 17000 + w,
                                }
                            )
                        ws = []
                        for i in range(48):
                            srv.send({"cmd": "configure_prod", "clear_cache": True})
                            req = {
                                "cmd": "move",
                                "game": lane,
                                "moves": [],
                                "controller_mode": "quartz_prod",
                                "budget_scope": "search",
                                "budget_us": 8000,
                                "hard_budget": True,
                                "require_evaluator": True,
                                "seed": 1740470 + li * 100 + i,
                            }
                            r = srv.send(req)["response"]
                            assert (
                                "error" not in r
                                and r["budget_scope"] == "search"
                                and r["evaluator_sha256"] == ckpt_sha
                            )
                            srf.write(
                                json.dumps(
                                    {
                                        "lane": lane,
                                        "request": req,
                                        "response": {
                                            "budget_scope": r["budget_scope"],
                                            "evaluator_sha256": r["evaluator_sha256"],
                                            "wall_ms": r["wall_ms"],
                                            "block0_overrun": bool(
                                                r.get("block0_overrun")
                                            ),
                                        },
                                    }
                                )
                                + "\n"
                            )
                            w_us = float(r["wall_ms"]) * 1000.0
                            ws.append(w_us)
                            search_total_q += 1
                            if w_us > 12000.0:
                                search_gt12 += 1
                            if r.get("block0_overrun"):
                                search_block0 += 1
                        search_lane_p95[lane] = round(_pct95(ws), 2)
                    finally:
                        srv.close()
                        gs.close()
                        del worker
    finally:
        del net
    peak_vram_mib = torch.cuda.max_memory_reserved() / (1024.0**2)
    nvsmi_mem = sp.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    max_search_p95_us = max(search_lane_p95.values())
    assert (
        max_search_p95_us <= 8000.0
        and search_gt12 == 0
        and search_block0 == 0
        and peak_vram_mib <= 4096.0
    ), (max_search_p95_us, search_gt12, search_block0, peak_vram_mib)

    # 3. Standard `search`-scope direct arena vs v1.2.0 (`Gen2-174`, 192 swapped-color pairs/lane = 3,456 games, kept separate from G01 P8!)
    torch.cuda.empty_cache()
    munlockall_best_effort()
    mlock_resident_pages(256, include_files=False)
    w_cores = freeze.get("worker_cpu_cores", [0, 1, 12, 13])
    try:
        os.sched_setaffinity(
            0,
            set(freeze.get("arena_cpu_cores", list(range(2, 9)) + list(range(14, 21)))),
        )
    except OSError:
        pass
    rc_w_v01 = SubprocessMultiLaneWorkerV13(ckpt_g2, "v13", cpu_cores=w_cores)
    ref_w_v01 = SubprocessMultiLaneWorkerV13(ckpt_g2, "legacy170", cpu_cores=w_cores)
    by_fam = defaultdict(list)
    lane_scores = {}
    total_games = 0
    arena_log_p = nvme_stage / "v01_search_games.jsonl"
    try:
        with arena_log_p.open("w", encoding="utf-8") as af:
            for li, lane in enumerate(ALL_LANES):
                obs = (
                    ASSETS
                    / "observers"
                    / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
                )
                sess = PairedArenaSession(
                    lane=lane,
                    rc_bin=rc_bin,
                    ref_bin=v12_bin,
                    ckpt_path=ckpt_g2,
                    obs_path=obs,
                    rc_protocol="v13",
                    ref_protocol="legacy170",
                    warmup_requests=16,
                    external_rc_sock=rc_w_v01.sock_for(lane),
                    external_ref_sock=ref_w_v01.sock_for(lane),
                    ckpt_sha_override=rc_w_v01.ckpt_sha,
                )
                sc = []
                try:
                    for pi, op in enumerate(bank[lane][:192]):
                        for sw, rc_pl in enumerate((1, -1)):
                            g, _ = sess.play_game(
                                opening=op,
                                rc_player=rc_pl,
                                seed=2026230000 + li * 10000 + pi * 10 + sw,
                                budget_scope="search",
                                budget_us=8000,
                                budget_reserve_us=None,
                                max_plies_cap=(900 if lane == "go9_cn" else None),
                                pair_idx=pi,
                                swap_idx=sw,
                                stratum="v01_search_direct",
                            )
                            assert g["terminal"], g
                            sc.append(g["score"])
                            total_games += 1
                            af.write(
                                json.dumps({k: v for k, v in g.items() if k != "moves"})
                                + "\n"
                            )
                finally:
                    sess.close()
                m_sc = float(sum(sc) / len(sc))
                lane_scores[lane] = {"games": len(sc), "mean_score": round(m_sc, 5)}
                by_fam[FAM_MAP[lane]].append(m_sc)
                print(
                    f"[V01 search] {lane:16s} games={len(sc)} score={m_sc:.4f}",
                    flush=True,
                )
    finally:
        rc_w_v01.close()
        ref_w_v01.close()
    macro_score = float(statistics.mean(statistics.mean(vs) for vs in by_fam.values()))
    macro_score_no_c4 = float(
        statistics.mean(
            statistics.mean(vs) for fm, vs in by_fam.items() if fm != "connect4"
        )
    )
    assert total_games == 3456

    req_sha = sha256_file(search_req_p)
    games_sha = sha256_file(arena_log_p)
    shutil.copyfile(search_req_p, EXT_V01 / "search_requests.jsonl.gz")
    shutil.copyfile(arena_log_p, EXT_V01 / "v01_search_games.jsonl")
    assert sha256_file(EXT_V01 / "search_requests.jsonl.gz") == req_sha
    assert sha256_file(EXT_V01 / "v01_search_games.jsonl") == games_sha
    shutil.rmtree(nvme_stage, ignore_errors=True)

    out = {
        "schema": "quartz_v13_v01_compat/1",
        "node": "V01",
        "attempt": ATTEMPT_V01,
        "rc_commit": freeze["rc_commit"],
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "v12_binary_sha256": sha256_file(v12_bin),
        "d03_recheck_all_ok": d03["all_ok"],
        "d03_recheck_sha256": sha256_file(d03_recheck_dir / "faults.json"),
        "c06_binary_sha256": c06_reg["binary_sha256"],
        "c07_binary_sha256": c07_par["binary_sha256"],
        "g_prod_04_search": {
            "total_queries": search_total_q,
            "per_lane_p95_us": search_lane_p95,
            "max_lane_p95_us": max_search_p95_us,
            "queries_gt_12ms": search_gt12,
            "block0_overruns": search_block0,
            "peak_vram_reserved_mib": round(peak_vram_mib, 2),
            "nvidia_smi_snapshot": nvsmi_mem,
            "raw_requests_sha256": req_sha,
            "checkpoint_sha256": sha256_file(ckpt),
        },
        "search_direct_vs_v12": {
            "evaluator_sha256": sha256_file(ckpt_g2),
            "total_games": total_games,
            "macro_score_7fam": round(macro_score, 5),
            "macro_score_6fam_no_connect4": round(macro_score_no_c4, 5),
            "lanes": lane_scores,
            "raw_games_sha256": games_sha,
        },
        "separated_from_g01_p8": True,
        "elapsed_s": round(time.time() - t0, 2),
    }
    home_s = str(Path.home())
    (out_dir / "compat.json").write_text(
        json.dumps(out, indent=2, sort_keys=True).replace(home_s, "~") + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": f"v01_compat_a{ATTEMPT_V01}",
                "argv": ["./venv/bin/python", "-B", "tools/v13/v01_compat.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# V01 Drift Audit (attempt-{ATTEMPT_V01})\n\n"
        f"- Clean RC binary `{freeze['rc_binary_sha256'][:16]}...` re-verified D03 fault matrix (`all_ok=true`).\n"
        f"- `G_PROD_04` standard `search` 8ms gate: `max_lane_p95_us={max_search_p95_us}`, `>12ms={search_gt12}`, `block0={search_block0}`, `VRAM={peak_vram_mib:.1f} MiB` (`{nvsmi_mem}`).\n"
        f"- Standard `search`-scope direct arena vs v1.2.0 (`Gen2-174`): `{total_games}` games, 7-family macro `{macro_score:.4f}`, Connect4-excluded 6-family macro `{macro_score_no_c4:.4f}` (kept separate from G01 P8).\n- Verdict: VERIFIED.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "V01",
                "source": freeze["rc_commit"],
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "Frozen RC D03 recheck, G_PROD_04 search 8ms 9-lane gate, and 3,456-game search-scope direct arena vs v1.2.0.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "V01",
                "attempt": ATTEMPT_V01,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "checks": {
                    "g_prod_04_ok": True,
                    "games": total_games,
                    "macro": round(macro_score, 5),
                    "macro_no_c4": round(macro_score_no_c4, 5),
                    "go9_cn_cap": 900,
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "max_search_p95_us": max_search_p95_us,
                "macro_search_score": round(macro_score, 4),
                "vram_mib": round(peak_vram_mib, 1),
            }
        )
    )
    return 0


if __name__ == "__main__":
    rc = main()
    if "torch" in sys.modules and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
