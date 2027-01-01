#!/usr/bin/env python3
"""Collect machine-readable Origin165 evidence (EVIDENCE165.json) with strictly typed 4-bucket compute accounting.

Four strictly non-overlapping compute buckets:
  1. science_cpu_seconds (native commands + diagnostic probes + load-spike replays + host CPU of GPU runs)
  2. science_gpu_seconds (RTX 3070 GPU time in C03 Stage-1/2 + CLS followup + C04 Ab-Initio Gen1-3 + archived C03/C04 diagnostic attempts)
  3. engineering_cpu_seconds (C02 build/unit tests + C08 clean git-archive build/full test suite)
  4. backup_and_verification_cpu_seconds (PUBLICATION165.jsonl checkpoints + RESTORE165.json restore checks)
"""

import glob
import gzip
import json
from pathlib import Path

import common165 as C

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
    for f in sorted(glob.glob(str(RUN / "cost165/*.json"))):
        v = read(f)
        if v and "cost" in v and "whole_command_cpu_s" in v["cost"]:
            c = commands.setdefault(
                v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
            )
            c["cpu_s"] += float(v["cost"]["whole_command_cpu_s"])
            c["wall_s"] += float(v["cost"].get("wall_s", 0.0))
            c["invocations"] += 1

    # Archived prior GPU attempt receipts (strictly accounted; not double-counted in commands)
    prior_attempts = {}
    prior_gpu_s = 0.0
    prior_host_cpu_s = 0.0
    for f in sorted(glob.glob(str(RUN / "cost165/c0*_attempt*_gpu.json"))):
        v = read(f)
        if v:
            prior_attempts[Path(f).stem] = v
            prior_gpu_s += float(v.get("gpu_seconds", 0.0))
            prior_host_cpu_s += float(v.get("cpu_seconds", 0.0))

    # Record superseded load-spike replays transparently
    replays = {}
    for sp in sorted(glob.glob(str(RUN / "games165/*_attempt*_loadspike.json.gz"))):
        name = Path(sp).name
        lane = name.split("_attempt")[0]
        tag = "attempt" + name.split("_attempt")[1].replace(".json.gz", "")
        with gzip.open(sp, "rt") as f:
            d1 = json.load(f)
        with gzip.open(RUN / "games165" / f"{lane}.json.gz", "rt") as f:
            d2 = json.load(f)
        replays.setdefault(
            lane,
            dict(
                attempts={},
                final_valid=dict(
                    cpu_s=d2["allin_cpu_ns"] / 1e9,
                    max_base_entry=d2["max_baseline_entry_ratio"],
                    note=d2.get("replay_note"),
                ),
            ),
        )["attempts"][tag] = dict(
            cpu_s=d1["allin_cpu_ns"] / 1e9,
            max_base_entry=d1["max_baseline_entry_ratio"],
            load=(d1["load_at_start"], d1["load_at_end"]),
        )

    games_per_lane = {}
    for f in sorted(glob.glob(str(RUN / "games165/*.json.gz"))):
        if "attempt" in Path(f).name:
            continue
        with gzip.open(f, "rt") as s:
            g = json.load(s)
        games_per_lane[g["lane"]] = g["allin_cpu_ns"] / 1e9

    s1 = read(RUN / "models165/stage1/STAGE1_SUMMARY165.json") or {}
    s2 = read(RUN / "models165/stage2/STAGE2_SUMMARY165.json") or {}
    cls_f = read(RUN / "models165/cls_followup/CLS_FOLLOWUP165.json") or {}
    rg_sum = read(RUN / "regen165/REGEN165_SUMMARY.json") or {}
    sel_cal = read(RUN / "models165/repaired/REPAIR165_SELECT.json") or {}
    sa = read(RUN / "timing165/TT_SERVER_AUDIT165.json") or {}
    ext_p = read(RUN / "external165/HETERO_PROBE165.json") or {}
    ext_g = read(RUN / "external165/HETERO_GAMES165.json") or {}

    ab_gpu_by_gen = {}
    ab_gpu_total = 0.0
    ab_host_cpu_total = 0.0
    for w in (8, 16):
        for g in (1, 2, 3):
            ts = (
                read(
                    RUN / "abinitio165" / f"w{w}" / f"gen{g}" / "TRAIN_SUMMARY165.json"
                )
                or {}
            )
            gs = float(ts.get("gpu_seconds_total", 0.0))
            cs = float(ts.get("cpu_seconds_total", gs))
            ab_gpu_by_gen[f"w{w}_gen{g}"] = dict(gpu_seconds=gs, host_cpu_seconds=cs)
            ab_gpu_total += gs
            ab_host_cpu_total += cs

    gpu_s1 = float(s1.get("gpu_seconds_total", 0.0))
    gpu_s2 = float(s2.get("gpu_seconds_total", 0.0))
    gpu_cls = float(cls_f.get("gpu_seconds_total", 0.0))
    total_gpu_s = gpu_s1 + gpu_s2 + gpu_cls + ab_gpu_total + prior_gpu_s
    gpu_host_cpu = (
        float(s1.get("cpu_seconds_total", 0.0))
        + float(s2.get("cpu_seconds_total", 0.0))
        + float(cls_f.get("cpu_seconds_total", 0.0))
        + ab_host_cpu_total
        + prior_host_cpu_s
    )

    regen_cpu = float((rg_sum.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    sel_cal_cpu = float((sel_cal.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    sa_cpu = float((sa.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    ext_cpu = (
        float(ext_p.get("allin_cpu_ns", 0)) + float(ext_g.get("allin_cpu_ns", 0))
    ) / 1e9
    extra_regen = 0.0 if "regen_cn" in commands else regen_cpu
    extra_sel_cal = 0.0 if "select_cal_cn" in commands else sel_cal_cpu
    extra_sa = 0.0 if "server_audit" in commands else sa_cpu
    cmd_cpu_s = (
        sum(c["cpu_s"] for c in commands.values())
        + extra_regen
        + extra_sel_cal
        + extra_sa
        + ext_cpu
    )

    science = dict(
        native_commands=commands,
        regen_512_cpu_s=regen_cpu,
        select_cal_cpu_s=sel_cal_cpu,
        server_audit_g5d_cpu_s=sa_cpu,
        external_hetero_cpu_s=ext_cpu,
        low_load_replays=replays,
        games_per_lane_cpu_s=games_per_lane,
        gpu_training=dict(
            device="NVIDIA GeForce RTX 3070 8 GB (local workstation cosmosapjw)",
            env="/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python",
            c03_stage1_gpu_seconds=gpu_s1,
            c03_stage2_gpu_seconds=gpu_s2,
            c03_cls_go9cn_gpu_seconds=gpu_cls,
            c04_abinitio_final_gpu_seconds=ab_gpu_total,
            c04_abinitio_by_gen=ab_gpu_by_gen,
            archived_prior_attempts=prior_attempts,
            archived_prior_attempts_gpu_seconds=prior_gpu_s,
            total_gpu_seconds=total_gpu_s,
            host_cpu_seconds=gpu_host_cpu,
        ),
        total_science_cpu_seconds=cmd_cpu_s + gpu_host_cpu,
        total_science_gpu_seconds=total_gpu_s,
        note="GPU seconds are strictly separated from host CPU seconds; engineering and backup/verification costs are strictly separated below.",
    )

    b_c02 = read(RUN / "native165/BUILD165.json") or {}
    c02_chk = read(D / "C02_CHECK.json") or {}
    b_c08 = read(RUN / "native165/BUILD165_C08.json") or {}
    c02_eng_cpu = float(
        c02_chk.get("engineering_cpu_s", b_c02.get("total_engineering_cpu_s", 0.0))
    )
    c08_build_cpu = float(b_c08.get("build_cpu_seconds", 0.0))
    c08_test_cpu = float(b_c08.get("test_cpu_seconds", 0.0))
    engineering = dict(
        c02_build_and_targeted_tests=dict(
            build=b_c02, total_c02_engineering_cpu_seconds=c02_eng_cpu
        ),
        c08_clean_build_and_full_tests=b_c08,
        total_engineering_cpu_seconds=c02_eng_cpu + c08_build_cpu + c08_test_cpu,
        note="Release builds and native Rust test suites only; never mixed with science or backup compute.",
    )

    publication = C.rows(C.BACKUP / "PUBLICATION165.jsonl")
    restore = read(C.BACKUP / "RESTORE165.json")
    dedup = read(C.BACKUP / "DEDUP165.json")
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

    results = dict(
        deploy=read(RUN / "deploy165/DEPLOY165.json"),
        timing=read(RUN / "timing165/TIMING165.json"),
        abinitio_speed=read(RUN / "timing165/ABINITIO_SPEED165.json"),
        regime=read(RUN / "regime165/REGIME165.json"),
        server_audit=sa,
        evaluation=read(RUN / "learning165/EVAL165_SUMMARY.json"),
        abinitio_eval=read(RUN / "learning165/ABINITIO_EVAL165.json"),
        selection=read(RUN / "learning165/SELECTION165.json"),
        games=read(RUN / "games165/GAMES165.json"),
        external_probe_segregated=ext_p,
        external_games_segregated=ext_g,
        predictions=read(D / "PREDICTIONS165.json"),
        convergence=read(D / "CONVERGENCE165.json"),
    )

    out = dict(
        schema="origin165_evidence/v1",
        branch=C.BRANCH,
        parent=C.PARENT,
        checks=checks,
        compute_buckets=dict(
            science_cpu_seconds=science["total_science_cpu_seconds"],
            science_gpu_seconds=science["total_science_gpu_seconds"],
            engineering_cpu_seconds=engineering["total_engineering_cpu_seconds"],
            backup_and_verification_cpu_seconds=backup[
                "total_backup_and_verification_cpu_seconds"
            ],
        ),
        science=science,
        engineering=engineering,
        backup_and_verification=backup,
        results=results,
        producer_sha256=C.sha(__file__),
    )
    C.write(D / "EVIDENCE165.json", out)
    print("EVIDENCE165", json.dumps(out["compute_buckets"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
