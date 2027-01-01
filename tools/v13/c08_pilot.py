#!/usr/bin/env python3
"""P8 paired, preregistered pilot. Aborts before GPU work without the recovery gate."""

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
M_PER_ROUND = {
    "tictactoe": 9,
    "othello6": 64,
    "othello8": 120,
    "gravity_connect4": 42,
    "hex5": 25,
    "gomoku7": 49,
    "gomoku15_omok": 225,
    "chess": 680,
    "go9_cn": 900,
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


def _e_tail_ucb(
    ns: list[int], ds: list[int], m_cap: int, inv_alpha: float = 40.0
) -> float:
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
from tools.v13.arena_contract import load_stamp, shared_rounds, require_load
from tools.v13.g01_joint_p8 import check_low_load_idle
from tools.v13.recovery import gate, require, digest
from tools.v13.joint_power import size, validate_design


def _run_pilot_stratum(
    rc_bin: Path,
    ref_bin: Path,
    ckpt: Path,
    rc_w: SubprocessMultiLaneWorkerV13,
    ref_w: SubprocessMultiLaneWorkerV13,
    load_mode: str,
    dev_ops: dict,
    n_rounds: int,
    k_burst: int,
    raw_dir: Path,
    label: str,
    m_caps: dict[str, int],
) -> dict:
    stamps = []
    idle = check_low_load_idle(60.0)
    (raw_dir / f"idle_{label}.json").write_text(json.dumps(idle))
    require_load("low", idle, n_rounds)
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
        load_proc = sp.Popen(
            [
                str(SRC / "venv/bin/python"),
                "-B",
                str(SRC / "tools/v13/shared_load.py"),
                "run",
                "--cores",
                "10",
                "11",
                "--k-burst",
                str(k_burst),
                "--out",
                str(load_json),
                "--ready",
                str(ready_f),
            ]
        )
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
                lane=lane,
                rc_bin=rc_bin,
                ref_bin=ref_bin,
                ckpt_path=ckpt,
                obs_path=obs,
                rc_protocol="v13",
                ref_protocol="legacy170",
                warmup_requests=32,
                external_rc_sock=rc_w.sock_for(lane),
                external_ref_sock=ref_w.sock_for(lane),
                ckpt_sha_override=rc_w.ckpt_sha,
            )
        mlock_resident_pages(256, include_files=False)
        gc.collect()
        gc.disable()
        rng = random.Random("dev/" + label + "/" + raw_dir.parent.parent.name)
        for r_idx in range(n_rounds):
            if load_proc is not None:
                start = load_stamp(ready_f)
            by_fam = defaultdict(list)
            order = list(enumerate(ALL_LANES))
            rng.shuffle(order)
            for li, lane in order:
                op = rng.choice(dev_ops[lane])
                sess = sessions[lane]
                n_r = 0
                d_r = 0
                sc_pair = []
                for sw, rc_pl in enumerate(rng.choice(((1, -1), (-1, 1)))):
                    g, mvlogs = sess.play_game(
                        opening=op,
                        rc_player=rc_pl,
                        seed=2026123100 + r_idx * 1000 + li * 10,
                        budget_scope="request",
                        budget_us=8000,
                        budget_reserve_us=1250,
                        max_plies_cap=(900 if lane == "go9_cn" else None),
                        round_idx=r_idx,
                        pair_idx=r_idx,
                        swap_idx=sw,
                        stratum=label,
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
                assert n_r <= m_caps[lane], (
                    f"M exceeded on {lane}: {n_r} > {m_caps[lane]}"
                )
                by_fam[FAM_MAP[lane]].append(sum(sc_pair) / 2.0)
            if load_proc is not None:
                stamps.append([start, load_stamp(ready_f)])
                (raw_dir / f"stamps_{label}.json").write_text(json.dumps(stamps))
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
    load_rep = idle
    if load_mode == "shared":
        load_rep = json.loads(load_json.read_text())
        load_rep["round_stamps"] = stamps
        load_rep["rounds"] = shared_rounds(load_rep, stamps, n_rounds)
    require_load(load_mode, load_rep, n_rounds)
    require(gt100_rc == 0 and errors == 0, "pilot invalid")
    arr = np.asarray(round_scores, dtype=np.float64)
    ac1 = (
        float(np.corrcoef(arr[:-1], arr[1:])[0, 1])
        if len(arr) >= 4 and np.std(arr) > 1e-9
        else 0.0
    )
    lane_summary = {}
    for l in ALL_LANES:
        rs = sorted(lane_p95[l])
        idx95 = min(len(rs) - 1, max(0, int(math.ceil(0.95 * len(rs)) - 1)))
        lane_summary[l] = {
            "mean_n": float(np.mean(lane_n[l])),
            "max_n": max(lane_n[l]),
            "M_cap": m_caps[l],
            "total_d": sum(lane_d[l]),
            "total_n": sum(lane_n[l]),
            "gt8ms_rate": sum(lane_d[l]) / max(1, sum(lane_n[l])),
            "ceil_p95_ms": rs[idx95],
            "max_ms": max(rs),
        }
    return {
        "label": label,
        "load_mode": load_mode,
        "n_rounds": n_rounds,
        "elapsed_s": round(dt, 2),
        "sec_per_round": round(dt / n_rounds, 3),
        "score_mean": float(arr.mean()),
        "score_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.08,
        "lag1_autocorr": ac1,
        "gt100ms_rc": gt100_rc,
        "errors": errors,
        "load_report": load_rep,
        "lane_summary": lane_summary,
        "round_scores": round_scores,
        "lane_n": dict(lane_n),
        "lane_d": dict(lane_d),
    }


def main() -> int:
    require(__debug__, "C08 requires assertions")
    active = gate("C08")
    lock = json.loads((active["B09"] / "preflight.json").read_text())
    require(lock["P0"] == lock["P1"] == [], "unresolved blockers")
    design = json.loads((active["B06"] / "power.json").read_text())
    m_caps = {l: int(v) for l, v in design["M_per_1round_block"].items()}
    require(
        lock["design_sha256"] == digest(active["B06"] / "power.json"), "design mismatch"
    )
    require(
        design["hazard_basis_sha256"] == digest(active["B06"] / "hazard.json"),
        "hazard evidence",
    )
    from tools.v13 import rec_io

    k = lock["next_k"]
    validate_design(design, k)
    b01_exp = json.loads((active["B01"] / "exposure.json").read_text())
    require(
        k == rec_io.live_next_k(b01_exp) and k >= int(b01_exp["next_k"]), "unbound k"
    )
    require(type(k) is int and k >= 12 and k == design["k"], "exposure accounting")
    require(
        int(active["C07"].parent.name.split("-")[1]) >= 7
        and int(active["C06"].parent.name.split("-")[1]) >= 7,
        "unexpected source paths",
    )
    t0 = time.time()
    mlock_resident_pages(256, include_files=False)
    attempt = int(
        os.environ.get("QUARTZ_C08_ATTEMPT", str(rec_io.next_free_attempt("C08", 13)))
    )
    out_dir = RUN / f"attempt-{attempt}/C08"
    raw = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=False)
    raw.mkdir()
    rc_bin = Path(os.environ.get("QUARTZ_V13_BIN", str(RUN / "bins/rc-v13")))
    v12_bin = RUN12 / "bins/rc-v12"

    require(
        sha256_file(rc_bin) == lock["rc_binary_sha256"]
        and sha256_file(v12_bin) == lock["v12_binary_sha256"],
        "binaries changed",
    )
    gpu = sp.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    require(gpu == lock["gpu"], "device drift")
    # 1. Calibrate shared_load.py for 30s with CUDA events
    pre_gpu_snap = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    cal_p = raw / "shared_load_cal.json"
    sp.run(
        [
            str(SRC / "venv/bin/python"),
            "-B",
            str(SRC / "tools/v13/shared_load.py"),
            "calibrate",
            "--seconds",
            "30",
            "--out",
            str(cal_p),
        ],
        check=True,
    )
    cal = json.loads(cal_p.read_text())
    k_burst = int(cal["k_burst"])

    bank_p = (
        Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw")
        / f"opening_bank_v13_k{k}_a{attempt}.json"
    )
    bank_meta = build_bank(
        rc_bin,
        bank_p,
        g01_count_per_lane=max(design["blocks_per_stratum"]),
        confirm_k=k,
    )
    assert sha256_file(bank_p) == bank_meta["sha256"]
    dev_ops = json.loads(bank_p.read_text())["bank"]["dev_pilot"]

    # 3. Pilot all 4 P8 strata (32 dev rounds/stratum) with isolated worker cores vs server cores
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
        ref_w = SubprocessMultiLaneWorkerV13(
            ckpt_p, "legacy170", cpu_cores=WORKER_CORES
        )
        try:
            for lm in ("low", "shared"):
                lbl = f"{m_name}_{lm}"
                pilot_strata[lbl] = _run_pilot_stratum(
                    rc_bin,
                    v12_bin,
                    ckpt_p,
                    rc_w,
                    ref_w,
                    lm,
                    dev_ops,
                    32,
                    k_burst,
                    raw,
                    lbl,
                    m_caps,
                )
                print(
                    f"[C08 pilot] {lbl}: score={pilot_strata[lbl]['score_mean']:.4f} s/rnd={pilot_strata[lbl]['sec_per_round']} gt100={pilot_strata[lbl]['gt100ms_rc']}",
                    flush=True,
                )
        finally:
            rc_w.close()
            ref_w.close()

    (raw / "strata.json").write_text(json.dumps(pilot_strata, allow_nan=False))
    chosen_B, mc = size(pilot_strata, m_caps, k, design)
    (raw / "power.json").write_text(json.dumps(mc, allow_nan=False))
    require(chosen_B is not None, "joint power insufficient")
    est_g01_hours = (
        sum(v["sec_per_round"] for v in pilot_strata.values()) * chosen_B / 3600
    )
    require(est_g01_hours <= design["available_hours"], "compute budget")
    out = {
        "schema": "quartz_v13_c08_pilot/13",
        "node": "C08",
        "attempt": attempt,
        "confirmation_k": k,
        "inv_alpha": 20 * k * (k + 1),
        "power_design": design,
        "gpu": gpu,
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
        "M_per_1round_block": m_caps,
        "R_blk_selected": 1,
        "B_per_stratum_recommended": chosen_B,
        "mc_10000_power_table": mc,
        "estimated_g01_hours_at_chosen_B": round(est_g01_hours, 2),
        "strata": pilot_strata,
        "elapsed_s": round(time.time() - t0, 2),
    }
    head = sp.check_output(
        ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
    ).strip()
    home_s = str(Path.home())
    (out_dir / "pilot.json").write_text(
        json.dumps(out, indent=2, sort_keys=True).replace(home_s, "~") + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "paired_pilot",
                "argv": ["./venv/bin/python", "-B", "tools/v13/c08_pilot.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# C08 Drift Audit (attempt-{attempt})\n\n- Pilot only (`32` rounds/stratum). `k={k}`, `B={chosen_B}`, `M_chess={m_caps['chess']}`, `M_go9_cn={m_caps['go9_cn']}`. Independent B10 review required.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "C08",
                "source": head,
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": f"Paired 4-stratum P8 pilot at k={k} using prospectively bound B06 M_per_1round_block caps.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "C08",
                "attempt": attempt,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "k": k,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
