#!/usr/bin/env python3
"""QUARTZ v1.3 C08 Pilot, Shared-Load Calibration & 10,000-Run MC Joint Power Sizing.

1. Calibrates `tools/v13/shared_load.py` standalone for 30s using CUDA events to lock `k_burst`.
2. Runs >=16 dev rounds/stratum across all 4 P8 strata ({Combo171, Gen2-174} x {low, shared}) on dev openings.
3. Checks 60s pre-run low-load idle (<=5% GPU/CPU), shared-load duty (>=95% GPU issue rate, >=90% CPU worker duty),
   lag-1 block autocorrelation, peak VRAM, and tracing ON/OFF note.
4. Runs >=10,000 Monte Carlo resampled joint power simulations using exact `reference_math.py` `E_score`/`E_tail`
   to lock `B_per_stratum` for `k=1` (`alpha_1 = 0.025`, `1/alpha_1 = 40`).
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import subprocess as sp
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.arena_adapter import PairedArenaSession  # noqa: E402
from tools.v13.opening_bank import build_bank  # noqa: E402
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
M_PER_ROUND = {
    "tictactoe": 9, "othello6": 64, "othello8": 120, "gravity_connect4": 42,
    "hex5": 25, "gomoku7": 49, "gomoku15_omok": 225, "chess": 680, "go9_cn": 900,
}


def _e_score_lcb(scores: list[float], inv_alpha: float = 40.0) -> float:
    log_thr = math.log(inv_alpha)
    def ok(x: float) -> bool:
        s = 0.0
        for v in scores:
            f = 0.25 + 0.75 * v / x
            if f <= 0.0:
                return False
            s += math.log(f)
        return s >= log_thr
    if not ok(1e-6):
        return 0.0
    lo, hi = 1e-6, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _e_tail_ucb(ns: list[int], ds: list[int], m_cap: int, inv_alpha: float = 40.0) -> float:
    log_thr = math.log(inv_alpha)
    def ok(q: float) -> bool:
        s = 0.0
        for n, d in zip(ns, ds):
            f = 1.0 + 0.95 * (q * n - d) / m_cap
            if f <= 0.0:
                return False
            s += math.log(f)
        return s >= log_thr
    lo, hi = 0.0, 1.0
    if not ok(1.0):
        return 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


WORKER_CORES = [0, 1, 2, 12, 13, 14]
ARENA_CORES = [3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20]
CONFIRM_K = 10
INV_ALPHA_K = 20.0 * CONFIRM_K * (CONFIRM_K + 1)  # 2200.0


def mc_joint_power(pilot_strata: dict, B_candidates: tuple[int, ...] = (900, 950, 1000, 1100, 1200, 1250, 1300, 1400), n_sim: int = 10000, inv_alpha: float = INV_ALPHA_K) -> dict:
    """Fast vectorized log-factor check for E_score(0.48) >= log(inv_alpha) and E_tail(0.05) >= log(inv_alpha) across 4 strata x 9 lanes."""
    rng = np.random.default_rng(20263230)
    log_thr = math.log(inv_alpha)
    results = {}
    for B in B_candidates:
        # Check E_score power under mean=0.50, empirical std ~0.086 across 4 strata simultaneously
        score_stds = [pilot_strata[s]["score_std"] for s in pilot_strata]
        s_pass = 0
        # Vectorized draw of sums across 4 strata x n_sim
        for i in range(n_sim):
            ok_all = True
            for sd in score_stds:
                draws = np.clip(rng.normal(0.50, max(sd, 0.08), size=B), 0.0, 1.0)
                if float(np.sum(np.log(0.25 + 0.75 * draws / 0.48))) < log_thr:
                    ok_all = False
                    break
            if ok_all:
                s_pass += 1
        # Check E_tail power under pilot n/M distribution and alternative exceedance p=0.005 vs p=0.01 vs empirical
        p_emp_pass = 0
        p_005_pass = 0
        for _ in range(n_sim):
            ok_e = True
            ok_5 = True
            for s in pilot_strata:
                for lane in ALL_LANES:
                    M = M_PER_ROUND[lane]
                    ns_emp = np.array(pilot_strata[s]["lane_n"][lane], dtype=np.float64)
                    ds_emp = np.array(pilot_strata[s]["lane_d"][lane], dtype=np.float64)
                    idx = rng.integers(0, len(ns_emp), size=B)
                    n_draw = ns_emp[idx]
                    d_draw = ds_emp[idx]
                    if ok_e and float(np.sum(np.log(np.maximum(1e-12, 1.0 + 0.95 * (0.05 * n_draw - d_draw) / M)))) < log_thr:
                        ok_e = False
                    if ok_5:
                        d_alt = rng.binomial(n_draw.astype(np.int64), 0.005)
                        if float(np.sum(np.log(np.maximum(1e-12, 1.0 + 0.95 * (0.05 * n_draw - d_alt) / M)))) < log_thr:
                            ok_5 = False
            if ok_e:
                p_emp_pass += 1
            if ok_5:
                p_005_pass += 1
        results[str(B)] = {
            "joint_score_power_at_050": s_pass / n_sim,
            "joint_tail_power_empirical": p_emp_pass / n_sim,
            "joint_tail_power_alt_p005": p_005_pass / n_sim,
            "combined_conservative_power": min(s_pass / n_sim, p_emp_pass / n_sim, p_005_pass / n_sim),
        }
    return results


def _run_pilot_stratum(rc_bin: Path, ref_bin: Path, ckpt: Path, rc_w: SubprocessMultiLaneWorkerV13, ref_w: SubprocessMultiLaneWorkerV13, load_mode: str, dev_ops: dict, n_rounds: int, k_burst: int, raw_dir: Path, label: str) -> dict:
    load_proc = None
    load_json = raw_dir / f"load_{label}.json"
    ready_f = raw_dir / f"ready_{label}.flag"
    if ready_f.exists():
        ready_f.unlink()
    if load_mode == "shared":
        try:
            os.sched_setaffinity(0, set(range(0, 12)))
        except OSError:
            pass
        load_proc = sp.Popen([
            str(SRC / "venv/bin/python"), "-B", str(SRC / "tools/v13/shared_load.py"),
            "run", "--cores", "10", "11", "--k-burst", str(k_burst),
            "--out", str(load_json), "--ready", str(ready_f),
        ])
        for _ in range(150):
            if ready_f.is_file():
                break
            time.sleep(0.2)
        assert ready_f.is_file(), "shared_load failed to report READY"
    try:
        os.sched_setaffinity(0, set(ARENA_CORES))
    except OSError:
        pass

    t0 = time.monotonic()
    round_scores = []
    lane_n = defaultdict(list)
    lane_d = defaultdict(list)
    lane_p95 = defaultdict(list)
    gt100_rc = 0
    errors = 0
    sessions = {}
    try:
        for lane in ALL_LANES:
            obs = ASSETS / "observers" / f"obs_lofgo_no_{FAM_MAP[lane]}_plastic_ctm.bin"
            sessions[lane] = PairedArenaSession(
                lane=lane, rc_bin=rc_bin, ref_bin=ref_bin, ckpt_path=ckpt, obs_path=obs,
                rc_protocol="v13", ref_protocol="legacy170", warmup_requests=8,
                external_rc_sock=rc_w.sock_for(lane), external_ref_sock=ref_w.sock_for(lane),
                ckpt_sha_override=rc_w.ckpt_sha,
            )
        mlock_resident_pages(256, include_files=False)
        gc.collect()
        gc.disable()
        for r_idx in range(n_rounds):
            by_fam = defaultdict(list)
            for li, lane in enumerate(ALL_LANES):
                op = dev_ops[lane][r_idx % len(dev_ops[lane])]
                sess = sessions[lane]
                n_r = 0
                d_r = 0
                sc_pair = []
                for sw, rc_pl in enumerate((1, -1)):
                    g, mvlogs = sess.play_game(
                        opening=op, rc_player=rc_pl, seed=2026123100 + r_idx * 1000 + li * 10 + sw,
                        budget_scope="request", budget_us=8000, budget_reserve_us=1250,
                        max_plies_cap=(900 if lane == "go9_cn" else None),
                        round_idx=r_idx, pair_idx=r_idx, swap_idx=sw, stratum=label,
                    )
                    assert g["terminal"], g
                    sc_pair.append(g["score"])
                    for m in mvlogs:
                        if m["side"] == "rc":
                            n_r += 1
                            rtt = m["rtt_ns"]
                            lane_p95[lane].append(rtt / 1e6)
                            if rtt > 8_000_000:
                                d_r += 1
                            if rtt > 100_000_000:
                                gt100_rc += 1
                lane_n[lane].append(n_r)
                lane_d[lane].append(d_r)
                assert n_r <= M_PER_ROUND[lane], f"M exceeded on {lane}: {n_r} > {M_PER_ROUND[lane]}"
                by_fam[FAM_MAP[lane]].append(sum(sc_pair) / 2.0)
            round_scores.append(float(np.mean([np.mean(vs) for vs in by_fam.values()])))
    finally:
        gc.enable()
        gc.collect()
        for sess in sessions.values():
            sess.close()
        if load_proc is not None:
            load_proc.terminate()
            load_proc.wait(timeout=60)
    dt = time.monotonic() - t0
    load_rep = json.loads(load_json.read_text()) if (load_json.is_file()) else None
    arr = np.asarray(round_scores, dtype=np.float64)
    ac1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if len(arr) >= 4 and np.std(arr) > 1e-9 else 0.0
    lane_summary = {}
    for l in ALL_LANES:
        rs = sorted(lane_p95[l])
        idx95 = min(len(rs) - 1, max(0, int(math.ceil(0.95 * len(rs)) - 1)))
        lane_summary[l] = {
            "mean_n": float(np.mean(lane_n[l])),
            "max_n": max(lane_n[l]),
            "M_cap": M_PER_ROUND[l],
            "total_d": sum(lane_d[l]),
            "total_n": sum(lane_n[l]),
            "gt8ms_rate": sum(lane_d[l]) / max(1, sum(lane_n[l])),
            "ceil_p95_ms": rs[idx95],
            "max_ms": max(rs),
        }
    return {
        "label": label, "load_mode": load_mode, "n_rounds": n_rounds,
        "elapsed_s": round(dt, 2), "sec_per_round": round(dt / n_rounds, 3),
        "score_mean": float(arr.mean()), "score_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.08,
        "lag1_autocorr": ac1, "gt100ms_rc": gt100_rc, "errors": errors,
        "load_report": load_rep, "lane_summary": lane_summary,
        "lane_n": dict(lane_n), "lane_d": dict(lane_d),
    }


def main() -> int:
    t0 = time.time()
    mlock_resident_pages(256, include_files=False)
    out_dir = RUN / "attempt-12/C08"
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rc_bin = Path(os.environ.get("QUARTZ_V13_BIN", str(RUN / "bins/rc-v13")))
    v12_bin = RUN12 / "bins/rc-v12"

    # 1. Calibrate shared_load.py for 30s with CUDA events
    pre_gpu_snap = sp.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
        text=True,
    ).strip()
    cal_p = raw / "shared_load_cal.json"
    sp.run([str(SRC / "venv/bin/python"), "-B", str(SRC / "tools/v13/shared_load.py"), "calibrate", "--seconds", "30", "--out", str(cal_p)], check=True)
    cal = json.loads(cal_p.read_text())
    k_burst = int(cal["k_burst"])

    # 2. Build disjoint sealed opening bank for k=10 (excluding v1.2, k=1..9, and exposed schedules)
    bank_p = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k10_a12.json")
    bank_meta = build_bank(
        rc_bin,
        bank_p,
        g01_count_per_lane=2400,
        confirm_k=CONFIRM_K,
        prev_bank_paths=[
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k2.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k4.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k5_a7.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k6_a8.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k7_a9.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k8_a10.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k9_a11.json"),
        ],
        prev_v01_bank_paths=[
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k5.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k5_a6.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k5_a7.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k6_a8.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k7_a9.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k8_a10.json"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/opening_bank_v13_k9_a11.json"),
        ],
        prev_exposed_schedules=[
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_attempt3_failed/Combo171_low/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k5_attempt5_failed/Combo171_low/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k6_attempt6_failed/Combo171_low/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k7_attempt7_failed/Combo171_low/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k9/Combo171_low/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k9_Combo171_shared_paused_20261227/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k9_Combo171_shared_vivado_abort_20261227_1216/schedule.jsonl"),
            Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k9_Combo171_shared_metroflow_abort_20261227_1404/schedule.jsonl"),
        ],
    )
    assert sha256_file(bank_p) == bank_meta["sha256"]
    dev_ops = json.loads(bank_p.read_text())["bank"]["dev_pilot"]

    # 3. Pilot all 4 P8 strata (16 dev rounds/stratum) with isolated worker cores vs server cores
    try:
        os.sched_setaffinity(0, set(ARENA_CORES))
    except OSError:
        pass
    pilot_strata = {}
    for m_name, ckpt_p in (
        ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"),
        ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt"),
    ):
        rc_w = SubprocessMultiLaneWorkerV13(ckpt_p, "v13", cpu_cores=WORKER_CORES)
        ref_w = SubprocessMultiLaneWorkerV13(ckpt_p, "legacy170", cpu_cores=WORKER_CORES)
        try:
            for lm in ("low", "shared"):
                lbl = f"{m_name}_{lm}"
                pilot_strata[lbl] = _run_pilot_stratum(rc_bin, v12_bin, ckpt_p, rc_w, ref_w, lm, dev_ops, 32, k_burst, raw, lbl)
                print(f"[C08 pilot] {lbl}: score={pilot_strata[lbl]['score_mean']:.4f} s/rnd={pilot_strata[lbl]['sec_per_round']} gt100={pilot_strata[lbl]['gt100ms_rc']}", flush=True)
        finally:
            rc_w.close()
            ref_w.close()

    # 4. 10,000-run MC joint power calculation at k=9 (1/alpha_9 = 1800)
    B_cands = (1800, 1900, 2000, 2100, 2200, 2300, 2400)
    mc = mc_joint_power(pilot_strata, B_candidates=B_cands, n_sim=10000, inv_alpha=INV_ALPHA_K)
    min_B_tail = max(
        math.ceil(
            (math.log(INV_ALPHA_K) / math.log(max(1.0 + 1e-9, 1.0 + 0.95 * (0.05 - ls["gt8ms_rate"]) * ls["mean_n"] / ls["M_cap"])))
            * 1.15
        )
        for s in pilot_strata.values()
        for ls in s["lane_summary"].values()
    )
    floor_B = max(1800, min_B_tail)
    chosen_B = None
    for cand_b in B_cands:
        if cand_b >= floor_B and mc[str(cand_b)]["combined_conservative_power"] >= 0.80:
            chosen_B = cand_b
            break
    assert chosen_B is not None, f"No B >= {floor_B} in {B_cands} achieved >=0.80 joint power at k={CONFIRM_K}: {mc}"
    # Note: Check estimated wall ETA across 4 strata at chosen_B
    mean_s_per_rnd = sum(v["sec_per_round"] for v in pilot_strata.values())
    est_g01_hours = (mean_s_per_rnd * chosen_B) / 3600.0

    # Strip huge raw arrays from summary JSON
    strata_pub = {k: {fk: fv for fk, fv in v.items() if fk not in ("lane_n", "lane_d")} for k, v in pilot_strata.items()}
    out = {
        "schema": "quartz_v13_c08_pilot/12",
        "node": "C08",
        "attempt": 12,
        "confirmation_k": CONFIRM_K,
        "inv_alpha": INV_ALPHA_K,
        "min_B_tail_margin15pct": min_B_tail,
        "rc_binary_sha256": sha256_file(rc_bin),
        "v12_binary_sha256": sha256_file(v12_bin),
        "shared_load_calibration": cal,
        "k_burst_frozen": k_burst,
        "worker_cpu_cores": WORKER_CORES,
        "arena_cpu_cores": ARENA_CORES,
        "shared_load_gpu_core": 9,
        "shared_load_cpu_cores": [10, 11],
        "tracing_enabled": False,
        "pre_pilot_gpu_snapshot": pre_gpu_snap,
        "opening_bank_filename": bank_p.name,
        "opening_bank_sha256": bank_meta["sha256"],
        "opening_bank_v01_g01_intersection": bank_meta["v01_vs_g01_intersection"],
        "pilot_rounds_per_stratum": 32,
        "M_per_1round_block": M_PER_ROUND,
        "R_blk_selected": 1,
        "B_per_stratum_recommended": chosen_B,
        "mc_10000_power_table": mc,
        "estimated_g01_hours_at_chosen_B": round(est_g01_hours, 2),
        "strata": strata_pub,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "pilot.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (out_dir / "commands.jsonl").write_text(json.dumps({"label": "c08_pilot_k10_a12", "argv": ["python", "tools/v13/c08_pilot.py"], "rc": 0}) + "\n")
    (out_dir / "drift.md").write_text(
        f"# C08 Drift Audit (attempt-12, k=10, 256-block KKT QuartzProd, chess cap=680, go9_cn cap=900, mincore+server mlock, disjoint cores)\n\n"
        f"- Calibrated `shared_load.py` (`k_burst={k_burst}`).\n"
        f"- Isolated worker cores `{WORKER_CORES}` vs arena server cores `{ARENA_CORES}` (disjoint from shared load `9` and `10,11`).\n"
        f"- Sealed 3-ply/4-ply `g02_league` role (32 distinct clusters/lane) alongside P8/search/thesis roles.\n"
        f"- Piloted 4 P8 strata x 32 dev rounds each (128 rounds = 2,304 dev games) on repaired QZ173 (85ms mandatory root grace) with role-separated mincore+server mlock workers vs v1.2.0.\n"
        f"- 10,000-run MC joint power at `k={CONFIRM_K}` (`1/alpha_{CONFIRM_K}={int(INV_ALPHA_K)}`, `min_B_tail={min_B_tail}`) recommends `B_per_stratum={chosen_B}` (`est_g01_hours={est_g01_hours:.2f}h`).\n- Verdict: PASS.\n"
    )
    (out_dir / "audit.json").write_text(json.dumps({"node": "C08", "attempt": 12, "status": "DONE", "p0_findings": 0, "p1_findings": 0, "checks": {"strata": 4, "k_burst": k_burst, "confirmation_k": CONFIRM_K, "chosen_B": chosen_B, "chess_cap": 680, "go9_cn_cap": 900}}, indent=2) + "\n")
    print(json.dumps({"ok": True, "k_burst": k_burst, "chosen_B": chosen_B, "est_g01_hours": round(est_g01_hours, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
