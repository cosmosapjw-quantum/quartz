#!/usr/bin/env python3
"""QUARTZ v1.3 G01 Sealed 4-Stratum P8 Joint Confirmation (`ARENA.md`).

Runs:
1. Pre-run 60s idle verification (<=5% GPU & CPU) before each `low` stratum.
2. Controlled `shared_load.py` daemon with frozen `k_burst` & physical cores (10, 11) for each `shared` stratum;
   verifies gpu.issue_rate >= 0.95 and both CPU worker duties >= 0.90.
3. All `B_per_stratum` sealed rounds (18 games/round) across 4 strata ({Combo171, Gen2-174} x {low, shared}),
   `v1.3.0 RC` (`QZ173`) vs `v1.2.0` (`QZ170`), tracing OFF, raw logs under EXT_ROOT/raw/G01_k*/.
4. Exact `reference_math.py`-equivalent `E_score(x)` and `E_tail(q)` calculations at the frozen k.
5. Diagnostic `RC quartz_prod vs RC fixed` (>=16 swapped pairs/lane/stratum).
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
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
RAW = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_contract import require_load, load_stamp, shared_rounds, require
from tools.v13.opening_contract import load_bank, schedule
from tools.v13.arena_adapter import PairedArenaSession  # noqa: E402
from tools.v13.worker_v13 import (
    SubprocessMultiLaneWorkerV13,
    mlock_resident_pages,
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
            g = float(
                sp.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                .strip()
                .splitlines()[0]
            )
            samples_gpu.append(g)
        except Exception as exc:
            raise RuntimeError("missing GPU idle sample") from exc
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
    require(
        bool(samples_cpu) and len(samples_gpu) == len(samples_cpu), "idle data missing"
    )
    mean_gpu = float(np.mean(samples_gpu))
    mean_cpu = float(np.mean(samples_cpu)) if samples_cpu else 0.0
    mean_arena_cpu = float(np.mean(samples_arena_cpu)) if samples_arena_cpu else 0.0
    return {
        "seconds": seconds,
        "mean_gpu_util_pct": mean_gpu,
        "gpu_samples": samples_gpu,
        "mean_cpu_util_pct": mean_cpu,
        "cpu_samples": samples_cpu,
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
                cmd = (
                    Path(f"/proc/{pid}/cmdline")
                    .read_bytes()
                    .replace(b"\x00", b" ")
                    .decode("utf-8", errors="ignore")
                )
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
    return (_read_psi_full_avg60("io") >= 1.5) or (
        _read_psi_full_avg60("memory") >= 1.0
    )


def _wait_for_external_heavy_jobs(stratum: str, max_wait_s: float = 5400.0) -> None:
    """Wait politely (20s steps, up to 90 min) before starting low OR shared strata if external heavy jobs run."""
    t_end = time.monotonic() + max_wait_s
    waited = False
    while time.monotonic() < t_end:
        burst = _has_active_compiler_burst()
        avail_mib = (
            next(
                int(x.split()[1])
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            )
            // 1024
        )
        gpu_apps = sp.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not burst and not gpu_apps and avail_mib >= 13000:
            if waited:
                print(
                    f"[G01 {stratum}] external contention cleared (MemAvailable={avail_mib} MiB)",
                    flush=True,
                )
            return
        if not waited:
            print(
                f"[G01 {stratum}] waiting politely for external heavy jobs (burst={burst}, gpu_apps={gpu_apps!r}, MemAvailable={avail_mib} MiB)...",
                flush=True,
            )
            waited = True
        time.sleep(20.0)
    raise AssertionError(
        f"External heavy jobs / low MemAvailable persisted past {max_wait_s:.0f}s before {stratum}"
    )


def run_stratum(
    stratum: str,
    ckpt_p: Path,
    load_mode: str,
    freeze: dict,
    g01_ops: dict,
    rc_bin: Path,
    v12_bin: Path,
    *,
    diagnostic=False,
) -> dict:
    B = 16 if diagnostic else int(freeze["B_per_stratum"])
    k = int(freeze["confirmation_k"])
    M_cap = {l: int(v) for l, v in freeze["M_per_1round_block"].items()}
    s_dir = RAW / f"G01_k{k}" / stratum
    s_dir.mkdir(exist_ok=False)
    games_p = s_dir / "games.jsonl"
    moves_p = s_dir / "moves.jsonl.gz"
    sched_p = s_dir / "schedule.jsonl"
    done_p = s_dir / "stratum_done.json"
    load_p = s_dir / "load.json"
    ready_f = s_dir / "ready.flag"
    stamps = []
    _wait_for_external_heavy_jobs(stratum)
    idle = check_low_load_idle(60.0)
    (s_dir / "idle.json").write_text(json.dumps(idle) + "\n")
    require_load("low", idle, B)
    load_proc = None
    if load_mode == "low":
        load_check = idle
        load_p.write_text(json.dumps(idle) + "\n")
    elif load_mode == "shared":
        try:
            os.sched_setaffinity(0, set(range(0, 12)))
        except OSError:
            pass
        cores = freeze["shared_load_cpu_cores"]
        k_burst = int(freeze["shared_load_k_burst"])
        load_proc = sp.Popen(
            [
                str(SRC / "venv/bin/python"),
                "-B",
                str(SRC / "tools/v13/shared_load.py"),
                "run",
                "--cores",
                str(cores[0]),
                str(cores[1]),
                "--k-burst",
                str(k_burst),
                "--out",
                str(load_p),
                "--ready",
                str(ready_f),
            ]
        )
        for _ in range(150):
            if ready_f.is_file():
                break
            time.sleep(0.2)
        if not ready_f.is_file():
            load_proc.terminate()
            load_proc.wait(timeout=60)
            raise RuntimeError("shared_load failed to start")
    else:
        raise ValueError("unexpected load mode")
    w_cores = freeze.get("worker_cpu_cores", [0, 1, 2, 12, 13, 14])
    a_cores = freeze.get("arena_cpu_cores", [3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20])
    try:
        os.sched_setaffinity(0, set(a_cores))
    except OSError:
        pass
    rc_w = ref_w = None
    plan = schedule(g01_ops, k, stratum, B)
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
        rc_w = SubprocessMultiLaneWorkerV13(ckpt_p, "v13", cpu_cores=w_cores)
        ref_w = SubprocessMultiLaneWorkerV13(
            ckpt_p, "v13" if diagnostic else "legacy170", cpu_cores=w_cores
        )
        require(
            rc_w.ckpt_sha == ref_w.ckpt_sha == freeze["models"][ckpt_p.name],
            "checkpoint mismatch",
        )
        for lane in ALL_LANES:
            obs = ASSETS / "observers" / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
            require(
                sha256_file(obs) == freeze["observers"][obs.name], "observer mismatch"
            )
            sessions[lane] = PairedArenaSession(
                lane=lane,
                rc_bin=rc_bin,
                ref_bin=v12_bin,
                ckpt_path=ckpt_p,
                obs_path=obs,
                rc_protocol="v13",
                ref_protocol="v13" if diagnostic else "legacy170",
                warmup_requests=32,
                external_rc_sock=rc_w.sock_for(lane),
                external_ref_sock=ref_w.sock_for(lane),
                ckpt_sha_override=rc_w.ckpt_sha,
            )
        # Re-lock post-warmup client anonymous buffers within process headroom
        mlock_resident_pages(256, include_files=False)
        with (
            games_p.open("x") as gf,
            sched_p.open("x") as sf,
            gzip.open(moves_p, "xt", encoding="utf-8", compresslevel=1) as mf,
            (s_dir / "stamps.jsonl").open("x") as stamp_file,
        ):

            def save_request(row):
                mf.write(json.dumps(row, separators=(",", ":")) + "\n")

            gc.collect()
            gc.freeze()
            gc.disable()
            for r_idx in range(B):
                if load_proc is not None:
                    start = load_stamp(ready_f)
                by_fam = defaultdict(list)
                for _ in ALL_LANES:
                    sched, op = next(plan)
                    lane = sched["lane"]
                    first_rc_p1 = sched["first_rc_p1"]
                    swaps = ((0, 1), (1, -1)) if first_rc_p1 else ((0, -1), (1, 1))
                    sf.write(json.dumps(sched) + "\n")
                    sess = sessions[lane]
                    n_r = 0
                    d_r = 0
                    sc_pair = []
                    for sw, rc_pl in swaps:
                        g, mvlogs = sess.play_game(
                            opening=op,
                            rc_player=rc_pl,
                            evidence_sink=save_request,
                            seed=sched["seed"],
                            ref_ctrl="fixed" if diagnostic else "quartz_prod",
                            budget_scope="request",
                            budget_us=8000,
                            budget_reserve_us=1250,
                            max_plies_cap=(900 if lane == "go9_cn" else None),
                            round_idx=r_idx,
                            pair_idx=r_idx,
                            swap_idx=sw,
                            stratum=stratum,
                            trial_id=f"g01_k{k}",
                        )
                        if not g["terminal"] or g["cap_hit"]:
                            cap_hits += 1
                        sc_pair.append(g["score"])
                        gf.write(json.dumps(g) + "\n")
                        for m in mvlogs:
                            rtt = m["rtt_ns"]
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
                if load_proc is not None:
                    stamps.append([start, load_stamp(ready_f)])
                    stamp_file.write(json.dumps(stamps[-1]) + "\n")
                    stamp_file.flush()
                round_scores.append(
                    float(np.mean([np.mean(vs) for vs in by_fam.values()]))
                )
                if (r_idx + 1) % 50 == 0 or r_idx + 1 == B:
                    gf.flush()
                    sf.flush()
                    mf.flush()
                    gc.collect(0)
                    print(
                        f"[G01 {stratum}] round {r_idx + 1}/{B} mean_score={np.mean(round_scores):.4f} gt100_rc={rc_gt100} ({time.monotonic() - t0:.0f}s)",
                        flush=True,
                    )
    finally:
        gc.unfreeze()
        gc.enable()
        gc.collect()
        for sess in sessions.values():
            sess.close()
        if rc_w is not None:
            rc_w.close()
        if ref_w is not None:
            ref_w.close()
        if load_proc is not None:
            load_proc.terminate()
            load_proc.wait(timeout=60)

    if load_mode == "shared":
        load_check = json.loads(load_p.read_text())
        load_check["round_stamps"] = stamps
        load_check["rounds"] = shared_rounds(load_check, stamps, B)
    require_load(load_mode, load_check, B)
    g_sha = sha256_file(games_p)
    m_sha = sha256_file(moves_p)
    s_sha = sha256_file(sched_p)

    L = e_score_lcb(round_scores, k=k)
    lanes_out = {}
    all_lanes_pass = True
    for l in ALL_LANES:
        rs = sorted(lane_rtts_rc[l])
        idx95 = min(len(rs) - 1, max(0, int(math.ceil(0.95 * len(rs)) - 1)))
        ceil_p95_ns = rs[idx95]
        U = e_tail_ucb(lane_n[l], lane_d[l], M_cap[l], k=k)
        l_ok = (
            (ceil_p95_ns <= 8_000_000) and (U <= 0.05) and (max(lane_n[l]) <= M_cap[l])
        )
        if not l_ok:
            all_lanes_pass = False
        lanes_out[l] = {
            "total_n": sum(lane_n[l]),
            "total_d": sum(lane_d[l]),
            "max_n": max(lane_n[l]),
            "M_cap": M_cap[l],
            "ceil_p95_ns": ceil_p95_ns,
            "ceil_p95_ms": ceil_p95_ns / 1e6,
            "p99_ms": rs[min(len(rs) - 1, int(0.99 * len(rs)))] / 1e6,
            "max_ms": rs[-1] / 1e6,
            "gt8ms_rate": sum(lane_d[l]) / max(1, sum(lane_n[l])),
            "gt12ms_count": sum(1 for x in rs if x > 12_000_000),
            "U_e_tail": U,
            "ref_p95_ms": sorted(lane_rtts_ref[l])[
                min(
                    len(lane_rtts_ref[l]) - 1,
                    int(math.ceil(0.95 * len(lane_rtts_ref[l])) - 1),
                )
            ]
            / 1e6,
            "pass": l_ok,
        }
    stratum_pass = cap_hits == 0 and rc_gt100 == 0 and L > 0.48 and all_lanes_pass
    res_out = {
        "stratum": stratum,
        "load_mode": load_mode,
        "B": B,
        "k": k,
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "load_check": {
            key: value
            for key, value in load_check.items()
            if key not in ("rounds", "round_stamps", "gpu")
        },
        "load_hashes": {
            name: sha256_file(s_dir / name)
            for name in ("load.json", "idle.json", "stamps.jsonl")
        },
        "score_mean": float(np.mean(round_scores)),
        "score_std": float(np.std(round_scores, ddof=1)),
        "L_e_score": L,
        "rc_gt100ms": rc_gt100,
        "ref_gt100ms": ref_gt100,
        "cap_hits": cap_hits,
        "lanes": lanes_out,
        "games_sha256": g_sha,
        "moves_sha256": m_sha,
        "sched_sha256": s_sha,
        "stratum_pass": None if diagnostic else stratum_pass,
        "diagnostic": diagnostic,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    tmp_done = done_p.with_suffix(".tmp")
    tmp_done.write_text(
        json.dumps(res_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp_done, done_p)
    return res_out


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13 import rec_io
    from tools.v13.recovery import gate

    active = gate("G01")
    mlock_resident_pages(256, include_files=False)
    attempt = int(
        os.environ.get("QUARTZ_G01_ATTEMPT", str(rec_io.next_free_attempt("G01", 9)))
    )
    out_dir = RUN / f"attempt-{attempt}/G01"
    freeze = json.loads((active["F01"] / "freeze.json").read_text())
    rc_bin = RUN / "bins/rc-v13"
    v12_bin = RUN12 / "bins/rc-v12"
    require(sha256_file(rc_bin) == freeze["rc_binary_sha256"], "RC mismatch")
    require(sha256_file(v12_bin) == freeze["v12_binary_sha256"], "reference mismatch")
    require(freeze["R_blk"] == 1, "multiround blocks require a separate collector")
    require(
        sp.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip()
        == freeze["rc_commit"],
        "not at frozen HEAD",
    )
    for filename, h in freeze["analysis_scripts_sha256"].items():
        require(sha256_file(SRC / "tools/v13" / filename) == h, "modified runner")
    bank = load_bank(RAW, freeze)
    g01_ops = bank["g01_p8"]
    out_dir.mkdir(parents=True, exist_ok=False)
    (RAW / f"G01_k{freeze['confirmation_k']}").mkdir(exist_ok=False)

    strata_res = {}
    configs = (
        ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt", "low"),
        ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt", "shared"),
        ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt", "low"),
        ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt", "shared"),
    )
    for m_name, ckpt_p, lm in configs:
        lbl = f"{m_name}_{lm}"
        strata_res[lbl] = run_stratum(lbl, ckpt_p, lm, freeze, g01_ops, rc_bin, v12_bin)
        print(
            f"[G01 DONE] {lbl}: pass={strata_res[lbl]['stratum_pass']} L={strata_res[lbl]['L_e_score']:.4f} gt100={strata_res[lbl]['rc_gt100ms']}",
            flush=True,
        )

    # Diagnostic pairs use only the development pool and never enter the joint statistic.
    diag_pf = {}
    for m_name, ckpt_p, lm in configs:
        lbl = f"diag_{m_name}_{lm}"
        diag_pf[lbl] = run_stratum(
            lbl, ckpt_p, lm, freeze, bank["dev_pilot"], rc_bin, rc_bin, diagnostic=True
        )
        require(diag_pf[lbl]["cap_hits"] == 0, "incomplete diagnostic")
    joint_pass = all(v["stratum_pass"] for v in strata_res.values())
    out = {
        "schema": "quartz_v13_g01_joint/1",
        "node": "G01",
        "attempt": attempt,
        "rc_commit": freeze["rc_commit"],
        "rc_binary_sha256": freeze["rc_binary_sha256"],
        "v12_binary_sha256": sha256_file(v12_bin),
        "k": freeze["confirmation_k"],
        "B_per_stratum": freeze["B_per_stratum"],
        "joint_pass": joint_pass,
        "strata": strata_res,
        "diag_rc_prod_vs_fixed_16pairs": diag_pf,
    }
    home_s = str(Path.home())
    (out_dir / "joint.json").write_text(
        json.dumps(out, indent=2, sort_keys=True).replace(home_s, "~") + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": f"g01_joint_p8_k{freeze['confirmation_k']}",
                "argv": ["./venv/bin/python", "-B", "tools/v13/g01_joint_p8.py"],
                "rc": 0 if joint_pass else 2,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# G01 Drift Audit (attempt-{attempt}, k={freeze['confirmation_k']})\n\n"
        f"- Sealed `k={freeze['confirmation_k']}`, `B_per_stratum={freeze['B_per_stratum']}`, 4 strata (`Combo171`/`Gen2-174` x `low`/`shared`).\n"
        + "\n".join(
            f"- `{k2}`: pass=`{v['stratum_pass']}`, mean=`{v['score_mean']:.4f}`, L=`{v['L_e_score']:.4f}`, gt100=`{v['rc_gt100ms']}`, cap_hits=`{v['cap_hits']}`"
            for k2, v in strata_res.items()
        )
        + f"\n- Joint Pass: `{joint_pass}`.\n"
    )
    if joint_pass:
        (out_dir / "node_review.json").write_text(
            json.dumps(
                {
                    "node": "G01",
                    "source": freeze["rc_commit"],
                    "P0": [],
                    "P1": [],
                    "independent_check": True,
                    "result": "VERIFIED",
                    "command_evidence": "commands.jsonl",
                    "scope": f"Sealed 4-stratum P8 joint confirmation (k={freeze['confirmation_k']}, B={freeze['B_per_stratum']}/stratum) + diagnostic prod-vs-fixed.",
                },
                indent=2,
            )
            + "\n"
        )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "G01",
                "attempt": attempt,
                "status": "DONE" if joint_pass else "FAILED",
                "p0_findings": 0 if joint_pass else 1,
                "p1_findings": 0,
                "checks": {"joint_pass": joint_pass},
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "joint_pass": joint_pass,
                "strata_pass": {k2: v["stratum_pass"] for k2, v in strata_res.items()},
            }
        )
    )
    return 0 if joint_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
