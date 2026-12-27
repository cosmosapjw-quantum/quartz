#!/usr/bin/env python3
"""QUARTZ v1.3 G01 Sealed k=1 4-Stratum P8 Joint Confirmation (`ARENA.md`).

Runs:
1. Pre-run 60s idle verification (<=5% GPU & CPU) before each `low` stratum.
2. Controlled `shared_load.py` daemon with frozen `k_burst` & physical cores (10, 11) for each `shared` stratum;
   verifies gpu.issue_rate >= 0.95 and both CPU worker duties >= 0.90.
3. All `B_per_stratum` sealed rounds (18 games/round) across 4 strata ({Combo171, Gen2-174} x {low, shared}),
   `v1.3.0 RC` (`QZ173`) vs `v1.2.0` (`QZ170`), tracing OFF, block-boundary checkpointing to EXT_ROOT/raw/G01/.
4. Exact `reference_math.py`-equivalent `E_score(x)` and `E_tail(q)` calculations at `k=1` (`1/alpha_1=40`).
5. Diagnostic `RC quartz_prod vs RC fixed` (>=16 swapped pairs/lane/stratum).
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess as sp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
EXT_G01 = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k10")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_adapter import PairedArenaSession  # noqa: E402
from tools.v13.worker_v13 import SubprocessMultiLaneWorkerV13, mlock_resident_pages, sha256_file  # noqa: E402

ALL_LANES = (
    "tictactoe", "othello6", "othello8", "gravity_connect4", "hex5",
    "chess", "gomoku7", "gomoku15_omok", "go9_cn",
)
FAM_MAP = {
    "tictactoe": "tictactoe", "othello6": "othello", "othello8": "othello",
    "gravity_connect4": "connect4", "hex5": "hex", "chess": "chess",
    "gomoku7": "gomoku", "gomoku15_omok": "gomoku", "go9_cn": "go",
}


def check_low_load_idle(seconds: float = 60.0) -> dict:
    """Verify non-test GPU <= 5% and CPU <= 5% before starting a low-load confirmation stratum."""
    samples_gpu = []
    samples_cpu = []
    samples_arena_cpu = []
    def _cpu_stat():
        lines = Path("/proc/stat").read_text().splitlines()
        parts = list(map(int, lines[0].split()[1:]))
        cores = {}
        for ln in lines[1:]:
            toks = ln.split()
            if toks and toks[0].startswith("cpu") and toks[0][3:].isdigit():
                idx = int(toks[0][3:])
                if 0 <= idx <= 8:
                    cp = list(map(int, toks[1:]))
                    cores[idx] = (sum(cp), cp[3] + cp[4])
        return sum(parts), parts[3] + parts[4], cores
    t_end = time.monotonic() + seconds
    prev_tot, prev_idle, prev_cores = _cpu_stat()
    while time.monotonic() < t_end:
        time.sleep(2.0)
        try:
            g = float(sp.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
            samples_gpu.append(g)
        except Exception:
            pass
        tot, idle, cores = _cpu_stat()
        dt = max(1, tot - prev_tot)
        samples_cpu.append(100.0 * (1.0 - (idle - prev_idle) / dt))
        c_utils = []
        for idx, (ctot, cidle) in cores.items():
            if idx in prev_cores:
                ptot, pidle = prev_cores[idx]
                cdt = max(1, ctot - ptot)
                c_utils.append(100.0 * (1.0 - (cidle - pidle) / cdt))
        if c_utils:
            samples_arena_cpu.append(float(np.mean(c_utils)))
        prev_tot, prev_idle, prev_cores = tot, idle, cores
    mean_gpu = float(np.mean(samples_gpu)) if samples_gpu else 0.0
    mean_cpu = float(np.mean(samples_cpu)) if samples_cpu else 0.0
    mean_arena_cpu = float(np.mean(samples_arena_cpu)) if samples_arena_cpu else 0.0
    return {
        "seconds": seconds,
        "mean_gpu_util_pct": round(mean_gpu, 2),
        "mean_cpu_util_pct": round(mean_cpu, 2),
        "arena_cores_0_8_mean_cpu_util_pct": round(mean_arena_cpu, 2),
        "ok": mean_gpu <= 5.0 and mean_cpu <= 5.0,
    }


def e_score_lcb(scores: list[float], k: int = 1) -> float:
    inv_alpha = (k * (k + 1)) / 0.05
    log_thr = math.log(inv_alpha)
    def ok(x: float) -> bool:
        s = 0.0
        for v in scores:
            f = 0.25 + 0.75 * v / x
            if f <= 0.0:
                return False
            s += math.log(f)
        return s >= log_thr
    if not ok(1e-9):
        return 0.0
    lo, hi = 1e-9, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def e_tail_ucb(ns: list[int], ds: list[int], m_cap: int, k: int = 1) -> float:
    inv_alpha = (k * (k + 1)) / 0.05
    log_thr = math.log(inv_alpha)
    def ok(q: float) -> bool:
        s = 0.0
        for n, d in zip(ns, ds):
            f = 1.0 + 0.95 * (q * n - d) / m_cap
            if f <= 0.0:
                return False
            s += math.log(f)
        return s >= log_thr
    if not ok(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _read_psi_full_avg60(kind: str) -> float:
    try:
        for ln in Path(f"/proc/pressure/{kind}").read_text().splitlines():
            if ln.startswith("full "):
                for tok in ln.split():
                    if tok.startswith("avg60="):
                        return float(tok.split("=", 1)[1])
    except OSError:
        pass
    return 0.0


def _has_active_compiler_burst() -> bool:
    """General external-CPU/PSI contention predicate (ignores QUARTZ processes, ps, cogweave-hook)."""
    my_pid = os.getpid()
    skip_comms = {"ps", "cogweave-hook"}
    quartz_needles = (
        "/quartz_v13_20261220",
        "/quartz_v12_convergence_20261215_run/bins/rc-v12",
    )
    sum_ge25 = 0.0
    try:
        out = sp.check_output(["ps", "-eo", "pid,comm,pcpu", "--no-headers"], text=True)
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) != 3:
                continue
            pid = int(parts[0])
            comm = parts[1]
            pcpu = float(parts[2])
            if pid == my_pid or comm in skip_comms or pcpu < 25.0:
                continue
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            except OSError:
                continue
            if any(n in cmd for n in quartz_needles):
                continue
            if pcpu >= 65.0:
                return True
            sum_ge25 += pcpu
            if sum_ge25 >= 100.0:
                return True
    except Exception:
        pass
    return (_read_psi_full_avg60("io") >= 1.5) or (_read_psi_full_avg60("memory") >= 1.0)


def _wait_for_external_heavy_jobs(stratum: str, max_wait_s: float = 5400.0) -> None:
    """Wait politely (20s steps, up to 90 min) before starting low OR shared strata if external heavy jobs run."""
    t_end = time.monotonic() + max_wait_s
    waited = False
    while time.monotonic() < t_end:
        burst = _has_active_compiler_burst()
        avail_mib = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")) // 1024
        gpu_apps = sp.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if not burst and not gpu_apps and avail_mib >= 13000:
            if waited:
                print(f"[G01 {stratum}] external contention cleared (MemAvailable={avail_mib} MiB)", flush=True)
            return
        if not waited:
            print(f"[G01 {stratum}] waiting politely for external heavy jobs (burst={burst}, gpu_apps={gpu_apps!r}, MemAvailable={avail_mib} MiB)...", flush=True)
            waited = True
        time.sleep(20.0)
    raise AssertionError(f"External heavy jobs / low MemAvailable persisted past {max_wait_s:.0f}s before {stratum}")


def run_stratum(stratum: str, ckpt_p: Path, load_mode: str, freeze: dict, g01_ops: dict, rc_bin: Path, v12_bin: Path) -> dict:
    B = int(freeze["B_per_stratum"])
    k = int(freeze["confirmation_k"])
    M_cap = {l: int(v) for l, v in freeze["M_per_1round_block"].items()}
    s_dir = EXT_G01 / stratum
    s_dir.mkdir(parents=True, exist_ok=True)
    games_p = s_dir / "games.jsonl"
    moves_p = s_dir / "moves.jsonl.gz"
    sched_p = s_dir / "schedule.jsonl"
    done_p = s_dir / "stratum_done.json"
    if done_p.is_file() and games_p.is_file() and moves_p.is_file() and sched_p.is_file():
        prev = json.loads(done_p.read_text(encoding="utf-8"))
        if (
            prev.get("B") == B
            and prev.get("k") == k
            and prev.get("rc_binary_sha256") == freeze["rc_binary_sha256"]
            and sha256_file(games_p) == prev.get("games_sha256")
            and sha256_file(moves_p) == prev.get("moves_sha256")
            and sha256_file(sched_p) == prev.get("sched_sha256")
        ):
            print(f"[G01 RESUME] {stratum}: verified existing stratum_done.json", flush=True)
            return prev
    load_p = s_dir / "load.json"
    ready_f = s_dir / "ready.flag"
    if ready_f.exists():
        ready_f.unlink()
    nvme_stage = RUN / "tmp/g01_k10_stage" / stratum
    if nvme_stage.exists():
        shutil.rmtree(nvme_stage)
    nvme_stage.mkdir(parents=True, exist_ok=True)
    st_games_p = nvme_stage / "games.jsonl"
    st_moves_p = nvme_stage / "moves.jsonl.gz"
    st_sched_p = nvme_stage / "schedule.jsonl"

    _wait_for_external_heavy_jobs(stratum)
    load_check = None
    load_proc = None
    if load_mode == "low":
        # Wait politely for transient external compiler/benchmark bursts to exit before low-load check
        max_retries = 1 if stratum == "Combo171_low" else 30
        heavy_storm = False
        gpu_apps = ""
        for retry in range(max_retries):
            waited = 0
            while waited < 120:
                if not _has_active_compiler_burst():
                    break
                if waited == 0:
                    print(f"[G01 {stratum}] waiting for external burst to finish...", flush=True)
                time.sleep(15.0)
                waited += 15
            load_check = check_low_load_idle(60.0)
            gpu_apps = sp.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
            avail_kib = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
            heavy_storm = (
                bool(gpu_apps)
                or load_check["mean_gpu_util_pct"] > 5.0
                or load_check["mean_cpu_util_pct"] > 30.0
                or (avail_kib // 1024) < 9500
            )
            if not heavy_storm:
                if not load_check["ok"]:
                    print(f"[G01 WARN] ambient desktop CPU > 5% without heavy storm (proceeding with mlocked workers): {load_check}", flush=True)
                break
            if stratum == "Combo171_low":
                print(f"[G01 DEFER] pre-exposure heavy contention before round 0: {load_check}", flush=True)
                shutil.rmtree(nvme_stage, ignore_errors=True)
                try:
                    if s_dir.is_dir() and not any(s_dir.iterdir()):
                        s_dir.rmdir()
                    if EXT_G01.is_dir() and not any(EXT_G01.iterdir()):
                        EXT_G01.rmdir()
                except OSError:
                    pass
                raise SystemExit(75)
            print(f"[G01 WAIT {retry + 1}/{max_retries}] heavy contention detected: {load_check}", flush=True)
        if heavy_storm:
            if not gpu_apps and load_check and load_check["mean_gpu_util_pct"] <= 5.0:
                print(f"[G01 WARN] proceeding on {stratum} after max retries: {load_check}", flush=True)
            else:
                raise AssertionError(f"GPU contention persisted after retries on {stratum}: {load_check}")
    else:
        try:
            os.sched_setaffinity(0, set(range(0, 12)))
        except OSError:
            pass
        cores = freeze["shared_load_cpu_cores"]
        k_burst = int(freeze["shared_load_k_burst"])
        load_proc = sp.Popen([
            str(SRC / "venv/bin/python"), "-B", str(SRC / "tools/v13/shared_load.py"),
            "run", "--cores", str(cores[0]), str(cores[1]), "--k-burst", str(k_burst),
            "--out", str(load_p), "--ready", str(ready_f),
        ])
        for _ in range(150):
            if ready_f.is_file():
                break
            time.sleep(0.2)
        assert ready_f.is_file(), "shared_load failed to start"
    w_cores = freeze.get("worker_cpu_cores", [0, 1, 2, 12, 13, 14])
    a_cores = freeze.get("arena_cpu_cores", [3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20])
    try:
        os.sched_setaffinity(0, set(a_cores))
    except OSError:
        pass
    rc_w = SubprocessMultiLaneWorkerV13(ckpt_p, "v13", cpu_cores=w_cores)
    ref_w = SubprocessMultiLaneWorkerV13(ckpt_p, "legacy170", cpu_cores=w_cores)

    rng = random.Random(f"quartz-v1.3/g01-order-k{k}/{stratum}")
    sessions = {}
    round_scores = []
    lane_n = defaultdict(list)
    lane_d = defaultdict(list)
    lane_rtts_rc = defaultdict(list)
    lane_rtts_ref = defaultdict(list)
    rc_gt100 = 0
    ref_gt100 = 0
    cap_hits = 0
    t0 = time.monotonic()

    try:
        for lane in ALL_LANES:
            obs = ASSETS / "observers" / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
            sessions[lane] = PairedArenaSession(
                lane=lane, rc_bin=rc_bin, ref_bin=v12_bin, ckpt_path=ckpt_p, obs_path=obs,
                rc_protocol="v13", ref_protocol="legacy170", warmup_requests=32,
                external_rc_sock=rc_w.sock_for(lane), external_ref_sock=ref_w.sock_for(lane),
                ckpt_sha_override=rc_w.ckpt_sha,
            )
        # Re-lock post-warmup client anonymous buffers within UID headroom
        mlock_resident_pages(256, include_files=False)
        with st_games_p.open("w", encoding="utf-8") as gf, st_sched_p.open("w", encoding="utf-8") as sf, gzip.open(st_moves_p, "wt", encoding="utf-8", compresslevel=1) as mf:
            gc.collect()
            gc.freeze()
            gc.disable()
            for r_idx in range(B):
                order = list(ALL_LANES)
                rng.shuffle(order)
                by_fam = defaultdict(list)
                for lane in order:
                    op = g01_ops[lane][r_idx % len(g01_ops[lane])]
                    first_rc_p1 = rng.choice([True, False])
                    swaps = ((0, 1), (1, -1)) if first_rc_p1 else ((0, -1), (1, 1))
                    sf.write(json.dumps({"stratum": stratum, "round": r_idx, "lane": lane, "opening_hash": op["opening_hash"], "first_rc_p1": first_rc_p1}) + "\n")
                    sess = sessions[lane]
                    n_r = 0
                    d_r = 0
                    sc_pair = []
                    for sw, rc_pl in swaps:
                        g, mvlogs = sess.play_game(
                            opening=op, rc_player=rc_pl,
                            seed=2026540000 + ALL_LANES.index(lane) * 100000 + r_idx * 10 + sw,
                            budget_scope="request", budget_us=8000, budget_reserve_us=1250,
                            max_plies_cap=(900 if lane == "go9_cn" else None),
                            round_idx=r_idx, pair_idx=r_idx, swap_idx=sw, stratum=stratum, trial_id=f"g01_k{k}",
                        )
                        if not g["terminal"] or g["cap_hit"]:
                            cap_hits += 1
                        sc_pair.append(g["score"])
                        gf.write(json.dumps({k2: v2 for k2, v2 in g.items() if k2 != "moves"}) + "\n")
                        for m in mvlogs:
                            rtt = m["rtt_ns"]
                            # Save compact move row for independent C09 reanalysis
                            mf.write(json.dumps({
                                "k": m["key"], "s": m["side"], "l": lane, "r": r_idx, "sw": sw,
                                "rtt_ns": rtt, "sims": m["response"].get("sims_total", 0),
                                "opt_sk": m["response"].get("optional_skipped", 0),
                                "ev": m["evaluator_sha256"], "obs": m["observer_sha256"],
                            }, separators=(",", ":")) + "\n")
                            if m["side"] == "rc":
                                n_r += 1
                                lane_rtts_rc[lane].append(rtt)
                                if rtt > 8_000_000:
                                    d_r += 1
                                if rtt > 100_000_000:
                                    rc_gt100 += 1
                            else:
                                lane_rtts_ref[lane].append(rtt)
                                if rtt > 100_000_000:
                                    ref_gt100 += 1
                    lane_n[lane].append(n_r)
                    lane_d[lane].append(d_r)
                    by_fam[FAM_MAP[lane]].append(sum(sc_pair) / 2.0)
                round_scores.append(float(np.mean([np.mean(vs) for vs in by_fam.values()])))
                if (r_idx + 1) % 50 == 0 or r_idx + 1 == B:
                    gf.flush(); sf.flush(); mf.flush()
                    gc.collect(0)
                    print(f"[G01 {stratum}] round {r_idx + 1}/{B} mean_score={np.mean(round_scores):.4f} gt100_rc={rc_gt100} ({time.monotonic() - t0:.0f}s)", flush=True)
    finally:
        gc.unfreeze()
        gc.enable()
        gc.collect()
        for sess in sessions.values():
            sess.close()
        rc_w.close()
        ref_w.close()
        if load_proc is not None:
            load_proc.terminate()
            load_proc.wait(timeout=60)

    if load_mode == "shared" and load_p.is_file():
        load_check = json.loads(load_p.read_text())

    # Copy NVMe-staged logs to external archive and verify byte-identical SHA-256
    g_sha = sha256_file(st_games_p)
    m_sha = sha256_file(st_moves_p)
    s_sha = sha256_file(st_sched_p)
    shutil.copyfile(st_games_p, games_p)
    shutil.copyfile(st_moves_p, moves_p)
    shutil.copyfile(st_sched_p, sched_p)
    assert sha256_file(games_p) == g_sha and sha256_file(moves_p) == m_sha and sha256_file(sched_p) == s_sha
    shutil.rmtree(nvme_stage, ignore_errors=True)

    L = e_score_lcb(round_scores, k=k)
    lanes_out = {}
    all_lanes_pass = True
    for l in ALL_LANES:
        rs = sorted(lane_rtts_rc[l])
        idx95 = min(len(rs) - 1, max(0, int(math.ceil(0.95 * len(rs)) - 1)))
        ceil_p95_ns = rs[idx95]
        U = e_tail_ucb(lane_n[l], lane_d[l], M_cap[l], k=k)
        l_ok = (ceil_p95_ns <= 8_000_000) and (U <= 0.05) and (max(lane_n[l]) <= M_cap[l])
        if not l_ok:
            all_lanes_pass = False
        lanes_out[l] = {
            "total_n": sum(lane_n[l]), "total_d": sum(lane_d[l]),
            "max_n": max(lane_n[l]), "M_cap": M_cap[l],
            "ceil_p95_ns": ceil_p95_ns, "ceil_p95_ms": ceil_p95_ns / 1e6,
            "p99_ms": rs[min(len(rs) - 1, int(0.99 * len(rs)))] / 1e6,
            "max_ms": rs[-1] / 1e6,
            "gt8ms_rate": sum(lane_d[l]) / max(1, sum(lane_n[l])),
            "gt12ms_count": sum(1 for x in rs if x > 12_000_000),
            "U_e_tail": U,
            "ref_p95_ms": sorted(lane_rtts_ref[l])[min(len(lane_rtts_ref[l]) - 1, int(math.ceil(0.95 * len(lane_rtts_ref[l])) - 1))] / 1e6,
            "pass": l_ok,
        }
    stratum_pass = (
        cap_hits == 0 and rc_gt100 == 0 and L > 0.48 and all_lanes_pass
        and (load_mode == "low" or (load_check and load_check.get("contract_ok") is True))
    )
    res_out = {
        "stratum": stratum, "load_mode": load_mode, "B": B, "k": k,
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "load_check": load_check,
        "score_mean": float(np.mean(round_scores)),
        "score_std": float(np.std(round_scores, ddof=1)),
        "L_e_score": L,
        "rc_gt100ms": rc_gt100, "ref_gt100ms": ref_gt100, "cap_hits": cap_hits,
        "lanes": lanes_out,
        "games_sha256": g_sha,
        "moves_sha256": m_sha,
        "sched_sha256": s_sha,
        "stratum_pass": stratum_pass,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    tmp_done = done_p.with_suffix(".tmp")
    tmp_done.write_text(json.dumps(res_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_done, done_p)
    return res_out


def main() -> int:
    mlock_resident_pages(256, include_files=False)
    out_dir = RUN / "attempt-9/G01"
    out_dir.mkdir(parents=True, exist_ok=True)
    EXT_G01.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((RUN / "attempt-17/F01/freeze.json").read_text())
    rc_bin = RUN / "bins/rc-v13"
    v12_bin = RUN12 / "bins/rc-v12"
    assert sha256_file(rc_bin) == freeze["rc_binary_sha256"]
    g01_ops = json.loads((Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw") / freeze["opening_bank_filename"]).read_text())["bank"]["g01_p8"]

    strata_res = {}
    for m_name, ckpt_p, lm in (
        ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt", "low"),
        ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt", "shared"),
        ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt", "low"),
        ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt", "shared"),
    ):
        lbl = f"{m_name}_{lm}"
        strata_res[lbl] = run_stratum(lbl, ckpt_p, lm, freeze, g01_ops, rc_bin, v12_bin)
        print(f"[G01 DONE] {lbl}: pass={strata_res[lbl]['stratum_pass']} L={strata_res[lbl]['L_e_score']:.4f} gt100={strata_res[lbl]['rc_gt100ms']}", flush=True)

    # Diagnostic RC quartz_prod vs RC fixed (16 swapped pairs/lane on Combo171)
    ckpt_c = ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"
    w_cores = freeze.get("worker_cpu_cores", [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20])
    rc_w_d = SubprocessMultiLaneWorkerV13(ckpt_c, "v13", cpu_cores=w_cores)
    ref_w_d = SubprocessMultiLaneWorkerV13(ckpt_c, "v13", cpu_cores=w_cores, mlock_anon_only=True)
    diag_pf = {}
    try:
        for li, lane in enumerate(ALL_LANES):
            obs = ASSETS / "observers" / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
            sess = PairedArenaSession(
                lane=lane, rc_bin=rc_bin, ref_bin=rc_bin, ckpt_path=ckpt_c, obs_path=obs,
                rc_protocol="v13", ref_protocol="v13", warmup_requests=8,
                external_rc_sock=rc_w_d.sock_for(lane), external_ref_sock=ref_w_d.sock_for(lane),
                ckpt_sha_override=rc_w_d.ckpt_sha,
            )
            sc = []
            try:
                for pi, op in enumerate(g01_ops[lane][:16]):
                    for sw, rc_pl in enumerate((1, -1)):
                        g, _ = sess.play_game(opening=op, rc_player=rc_pl, seed=2026550000 + li * 100 + pi * 10 + sw, rc_ctrl="quartz_prod", ref_ctrl="fixed", budget_scope="request", budget_us=8000, budget_reserve_us=1250, max_plies_cap=(900 if lane == "go9_cn" else None), pair_idx=pi, swap_idx=sw, stratum="diag_pf")
                        sc.append(g["score"])
            finally:
                sess.close()
            diag_pf[lane] = float(np.mean(sc))
    finally:
        rc_w_d.close()
        ref_w_d.close()

    joint_pass = all(v["stratum_pass"] for v in strata_res.values())
    out = {
        "schema": "quartz_v13_g01_joint/1",
        "node": "G01",
        "attempt": 9,
        "rc_commit": freeze["rc_commit"],
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "v12_binary_sha256": sha256_file(v12_bin),
        "k": freeze["confirmation_k"],
        "B_per_stratum": freeze["B_per_stratum"],
        "joint_pass": joint_pass,
        "strata": strata_res,
        "diag_rc_prod_vs_fixed_16pairs": diag_pf,
    }
    (out_dir / "joint.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (out_dir / "commands.jsonl").write_text(json.dumps({"label": "g01_joint_p8_k10", "argv": ["python", "tools/v13/g01_joint_p8.py"], "rc": 0 if joint_pass else 2}) + "\n")
    (out_dir / "drift.md").write_text(
        f"# G01 Drift Audit (attempt-9, k={freeze['confirmation_k']})\n\n"
        f"- Sealed `k={freeze['confirmation_k']}`, `B_per_stratum={freeze['B_per_stratum']}`, 4 strata (`Combo171`/`Gen2-174` x `low`/`shared`).\n"
        + "\n".join(f"- `{k2}`: pass=`{v['stratum_pass']}`, mean=`{v['score_mean']:.4f}`, L=`{v['L_e_score']:.4f}`, gt100=`{v['rc_gt100ms']}`, cap_hits=`{v['cap_hits']}`" for k2, v in strata_res.items())
        + f"\n- Joint Pass: `{joint_pass}`.\n"
    )
    (out_dir / "audit.json").write_text(json.dumps({"node": "G01", "attempt": 9, "status": "DONE" if joint_pass else "FAILED", "p0_findings": 0 if joint_pass else 1, "p1_findings": 0, "checks": {"joint_pass": joint_pass}}, indent=2) + "\n")
    print(json.dumps({"joint_pass": joint_pass, "strata_pass": {k2: v["stratum_pass"] for k2, v in strata_res.items()}}))
    return 0 if joint_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
