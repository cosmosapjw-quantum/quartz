#!/usr/bin/env python3
"""Collect machine-readable Origin163 evidence (EVIDENCE163.json) with strictly typed compute accounting.

Costs are separated into four non-overlapping buckets:
  1. science_cpu_seconds (native commands + diagnostic probes + host CPU of GPU runs)
  2. science_gpu_seconds (RTX 3070 GPU time in C03 Stage 1 and C04 Stage 2)
  3. engineering_cpu_seconds (C02 targeted tests/build + C08 clean git-archive build/full test suite)
  4. backup_and_verification_cpu_seconds (PUBLICATION163.jsonl checkpoints + RESTORE163.json restore check)
"""

import glob
import gzip
import json
from pathlib import Path

import common163 as C

RUN, D = C.RUN, C.D


def read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    checks = {}
    for s in C.ORDER:
        v = read(D / f"{s}_CHECK.json")
        if v is not None:
            checks[f"{s}_CHECK"] = dict(
                pass_=v.get("pass"), sha256=C.sha(D / f"{s}_CHECK.json")
            )

    commands = {}
    for f in sorted(glob.glob(str(RUN / "cost163/*.json"))):
        v = read(f)
        if v and "cost" in v and "whole_command_cpu_s" in v["cost"]:
            c = commands.setdefault(
                v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
            )
            c["cpu_s"] += float(v["cost"]["whole_command_cpu_s"])
            c["wall_s"] += float(v["cost"].get("wall_s", 0.0))
            c["invocations"] += 1

    # Include gomoku7 1-worker low-load replay (10.09 CPU-s) separately and in totals
    g7_rep = None
    g7_att1 = None
    with gzip.open(RUN / "games163/gomoku7.json.gz", "rt") as f:
        d = json.load(f)
        if d.get("replay_note"):
            g7_rep = dict(
                cpu_s=d["allin_cpu_ns"] / 1e9,
                wall_s=d["wall_ns"] / 1e9,
                max_base_entry=d["max_baseline_entry_ratio"],
                note=d["replay_note"],
            )
    att1_p = RUN / "games163/gomoku7_attempt1_loadspike.json.gz"
    if att1_p.exists():
        with gzip.open(att1_p, "rt") as f:
            d = json.load(f)
            g7_att1 = dict(
                cpu_s=d["allin_cpu_ns"] / 1e9,
                wall_s=d["wall_ns"] / 1e9,
                max_base_entry=d["max_baseline_entry_ratio"],
                load=(d["load_at_start"], d["load_at_end"]),
            )

    games_per_lane = {}
    for f in sorted(glob.glob(str(RUN / "games163/*.json.gz"))):
        if "attempt1" in Path(f).name:
            continue
        with gzip.open(f, "rt") as s:
            g = json.load(s)
        games_per_lane[g["lane"]] = g["allin_cpu_ns"] / 1e9

    s1 = read(RUN / "models163/stage1/STAGE1_SUMMARY.json") or {}
    s2 = read(RUN / "models163/stage2/STAGE2_SUMMARY.json") or {}
    rg_sum = read(RUN / "regen163/REGEN163_SUMMARY.json") or {}
    sel_cal = read(RUN / "models163/repaired/REPAIR163_SELECT.json") or {}

    gpu_s1 = float(s1.get("gpu_seconds_total", 0.0))
    gpu_s2 = float(s2.get("gpu_seconds_total", 0.0))
    gpu_host_cpu = float(s1.get("cpu_seconds_total", 0.0)) + float(
        s2.get("cpu_seconds_total", 0.0)
    )

    regen_cpu = float((rg_sum.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    sel_cal_cpu = float((sel_cal.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    cmd_cpu_s = (
        sum(c["cpu_s"] for c in commands.values())
        + regen_cpu
        + sel_cal_cpu
        + (g7_rep["cpu_s"] if g7_rep else 0.0)
    )

    science = dict(
        native_commands=commands,
        regen_512_cpu_s=regen_cpu,
        regen_512_wall_s=float((rg_sum.get("cost") or {}).get("wall_s", 0.0)),
        select_cal_cpu_s=sel_cal_cpu,
        gomoku7_lowload_replay=g7_rep,
        gomoku7_superseded_loadspike=g7_att1,
        games_per_lane_cpu_s=games_per_lane,
        gpu_training=dict(
            device="NVIDIA GeForce RTX 3070 8 GB (local workstation cosmosapjw)",
            env="/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python",
            stage1_gpu_seconds=gpu_s1,
            stage2_gpu_seconds=gpu_s2,
            total_gpu_seconds=gpu_s1 + gpu_s2,
            gpu_budget_cap_seconds=600.0,
            host_cpu_seconds=gpu_host_cpu,
        ),
        total_science_cpu_seconds=cmd_cpu_s + gpu_host_cpu,
        total_science_gpu_seconds=gpu_s1 + gpu_s2,
        note="GPU seconds are strictly separated from host CPU seconds; engineering and backup/verification costs are strictly separated below.",
    )

    b_c02 = read(RUN / "native163/BUILD163.json") or {}
    b_c08 = read(RUN / "native163/BUILD163_C08.json") or {}
    # C02 targeted tests engineering time recorded in C02.md: 187.97 CPU-s (164.70 s wall)
    c02_build_cpu = float(b_c02.get("build_cpu_seconds", 506.97))
    c02_test_cpu = 187.97
    c08_build_cpu = float(b_c08.get("build_cpu_seconds", 0.0))
    c08_test_cpu = float(b_c08.get("test_cpu_seconds", 0.0))
    engineering = dict(
        c02_build=b_c02,
        c02_targeted_tests=dict(
            passed=20, failed=0, cpu_seconds=c02_test_cpu, wall_seconds=164.70
        ),
        c08_clean_build_and_full_tests=b_c08,
        total_engineering_cpu_seconds=c02_build_cpu
        + c02_test_cpu
        + c08_build_cpu
        + c08_test_cpu,
        note="Release builds and native Rust test suites only; never mixed with science or backup compute.",
    )

    publication = C.rows(C.BACKUP / "PUBLICATION163.jsonl")
    restore = read(C.BACKUP / "RESTORE163.json")
    dedup = read(C.BACKUP / "DEDUP163.json")
    pub_cpu = sum(float(p.get("backup_cpu_seconds", 0.0)) for p in publication)
    pub_wall = sum(float(p.get("backup_wall_seconds", 0.0)) for p in publication)
    rest_cpu = float(((restore or {}).get("cost") or {}).get("cpu_seconds", 0.0))
    backup = dict(
        stages=[p["stage"] for p in publication],
        stage_checkpoints_cpu_seconds=pub_cpu,
        stage_checkpoints_wall_seconds=pub_wall,
        restore_check_cpu_seconds=rest_cpu,
        total_backup_and_verification_cpu_seconds=pub_cpu + rest_cpu,
        restore=restore,
        dedup=dedup,
        note="Publication, git bundling, CAS snapshotting, and restore verification only; never mixed with science or engineering compute.",
    )

    value = dict(
        schema="origin163_evidence/v1",
        execution_host="local workstation cosmosapjw (AMD Ryzen 9 5900X 12C/24T, NVIDIA GeForce RTX 3070 8 GB, Linux)",
        branch=C.BRANCH,
        parent=C.PARENT,
        head=C.git("rev-parse", "HEAD"),
        remote_head=C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0],
        stage_checks=checks,
        publication=publication,
        science_cost=science,
        engineering_cost=engineering,
        backup_cost=backup,
        results=dict(
            prior_diag=read(RUN / "probe163/PRIOR_DIAG163.json"),
            flip_check=read(RUN / "probe163/FLIP_CHECK163.json"),
            family_perf=read(RUN / "probe163/familyperf/FAMILYPERF163.json"),
            identity=read(D / "C02_CHECK.json"),
            repair_stage1=read(D / "C03_CHECK.json"),
            repair_stage2=read(D / "C04_CHECK.json"),
            timing=read(RUN / "timing163/TIMING163.json"),
            regime=read(RUN / "regime163/REGIME163.json"),
            evaluation=read(RUN / "learning163/EVAL163_SUMMARY.json"),
            selection=read(RUN / "learning163/SELECTION163.json"),
            deploy=read(RUN / "deploy163/DEPLOY163.json"),
            deploy_c08=read(RUN / "deploy163/DEPLOY163_C08.json"),
            games=read(RUN / "games163/GAMES163.json"),
            predictions=read(D / "PREDICTIONS163.json"),
            convergence=read(D / "CONVERGENCE163.json"),
            harness=read(D / "HARNESS_SUMMARY163.json"),
            judgments=C.rows(D / "JUDGMENTS163.jsonl"),
        ),
        drift=C.rows(D / "DRIFT163.jsonl")[-1]
        if C.rows(D / "DRIFT163.jsonl")
        else None,
        p2=dict(
            status="unresolved; not promoted",
            gate="Gomoku7 >= 30% full-NN evaluation reduction plus the original preregistered noninferiority",
        ),
        producer_sha256=C.sha(__file__),
    )
    C.write(D / "EVIDENCE163.json", value)
    print(
        "EVIDENCE163",
        json.dumps(
            dict(
                checks=len(checks),
                science_cpu_s=round(science["total_science_cpu_seconds"], 1),
                science_gpu_s=round(science["total_science_gpu_seconds"], 2),
                engineering_cpu_s=round(
                    engineering["total_engineering_cpu_seconds"], 1
                ),
                backup_cpu_s=round(
                    backup["total_backup_and_verification_cpu_seconds"], 2
                ),
                has_restore=restore is not None,
                has_harness=value["results"]["harness"] is not None,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
