#!/usr/bin/env python3
"""Collect machine-readable Origin164 evidence (EVIDENCE164.json) with strictly typed 4-bucket compute accounting.

Four strictly non-overlapping compute buckets:
  1. science_cpu_seconds (native commands + diagnostic probes + host CPU of GPU runs)
  2. science_gpu_seconds (RTX 3070 GPU time in C03 Stage-1, C04 Stage-2, and C04 144-model CLS training)
  3. engineering_cpu_seconds (C02 targeted tests/build + C08 clean git-archive build/full test suite)
  4. backup_and_verification_cpu_seconds (PUBLICATION164.jsonl checkpoints + RESTORE164.json restore checks)
"""

import glob
import gzip
import json
from pathlib import Path

import common164 as C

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
    for f in sorted(glob.glob(str(RUN / "cost164/*.json"))):
        v = read(f)
        if v and "cost" in v and "whole_command_cpu_s" in v["cost"]:
            c = commands.setdefault(
                v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
            )
            c["cpu_s"] += float(v["cost"]["whole_command_cpu_s"])
            c["wall_s"] += float(v["cost"].get("wall_s", 0.0))
            c["invocations"] += 1

    # Record superseded load-spike replay transparently if present
    replays = {}
    for sp in sorted(glob.glob(str(RUN / "games164/*_attempt1_loadspike.json.gz"))):
        lane = Path(sp).name.replace("_attempt1_loadspike.json.gz", "")
        with gzip.open(sp, "rt") as f:
            d1 = json.load(f)
        with gzip.open(RUN / "games164" / f"{lane}.json.gz", "rt") as f:
            d2 = json.load(f)
        replays[lane] = dict(
            attempt1_loadspike=dict(
                cpu_s=d1["allin_cpu_ns"] / 1e9,
                max_base_entry=d1["max_baseline_entry_ratio"],
                load=(d1["load_at_start"], d1["load_at_end"]),
            ),
            replay_valid=dict(
                cpu_s=d2["allin_cpu_ns"] / 1e9,
                max_base_entry=d2["max_baseline_entry_ratio"],
                note=d2.get("replay_note"),
            ),
        )

    games_per_lane = {}
    for f in sorted(glob.glob(str(RUN / "games164/*.json.gz"))):
        if "attempt1" in Path(f).name:
            continue
        with gzip.open(f, "rt") as s:
            g = json.load(s)
        games_per_lane[g["lane"]] = g["allin_cpu_ns"] / 1e9

    s1 = read(RUN / "models164/stage1/STAGE1_SUMMARY164.json") or {}
    s2 = read(RUN / "models164/stage2/STAGE2_SUMMARY164.json") or {}
    imp_tr = read(RUN / "models164/impact_students/IMPACT_TRAIN164.json") or {}
    rg_sum = read(RUN / "regen164/REGEN164_SUMMARY.json") or {}
    sel_cal = read(RUN / "models164/repaired/REPAIR164_SELECT.json") or {}
    sa = read(RUN / "timing164/TT_SERVER_AUDIT164.json") or {}
    ext_p = read(RUN / "external164/HETERO_PROBE164.json") or {}
    ext_g = read(RUN / "external164/HETERO_GAMES164.json") or {}

    gpu_s1 = float(s1.get("gpu_seconds_total", 0.0))
    gpu_s2 = float(s2.get("gpu_seconds_total", 0.0))
    gpu_imp = float(imp_tr.get("gpu_seconds_total", 0.0))
    gpu_host_cpu = (
        float(s1.get("cpu_seconds_total", 0.0))
        + float(s2.get("cpu_seconds_total", 0.0))
        + float(imp_tr.get("cpu_seconds_total", 0.0))
    )

    regen_cpu = float((rg_sum.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    sel_cal_cpu = float((sel_cal.get("cost") or {}).get("whole_command_cpu_s", 0.0))
    sa_cpu = (
        (sa.get("v5_stress") or {}).get("cpu_ns", 0)
        + (sa.get("rollback0_control") or {}).get("cpu_ns", 0)
    ) / 1e9
    ext_cpu = (
        float(ext_p.get("allin_cpu_ns", 0)) + float(ext_g.get("allin_cpu_ns", 0))
    ) / 1e9
    extra_regen = 0.0 if "regen" in commands else regen_cpu
    extra_sel_cal = 0.0 if "select_cal" in commands else sel_cal_cpu
    cmd_cpu_s = (
        sum(c["cpu_s"] for c in commands.values())
        + extra_regen
        + extra_sel_cal
        + sa_cpu
        + ext_cpu
    )

    science = dict(
        native_commands=commands,
        regen_512_cpu_s=regen_cpu,
        regen_512_wall_s=float((rg_sum.get("cost") or {}).get("wall_s", 0.0)),
        select_cal_cpu_s=sel_cal_cpu,
        server_audit_g5d_cpu_s=sa_cpu,
        external_hetero_cpu_s=ext_cpu,
        low_load_replays=replays,
        games_per_lane_cpu_s=games_per_lane,
        gpu_training=dict(
            device="NVIDIA GeForce RTX 3070 8 GB (local workstation cosmosapjw)",
            env="/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python",
            stage1_gpu_seconds=gpu_s1,
            stage2_gpu_seconds=gpu_s2,
            cls_impact_144models_gpu_seconds=gpu_imp,
            total_gpu_seconds=gpu_s1 + gpu_s2 + gpu_imp,
            gpu_budget_cap_seconds=600.0,
            host_cpu_seconds=gpu_host_cpu,
        ),
        total_science_cpu_seconds=cmd_cpu_s + gpu_host_cpu,
        total_science_gpu_seconds=gpu_s1 + gpu_s2 + gpu_imp,
        note="GPU seconds are strictly separated from host CPU seconds; engineering and backup/verification costs are strictly separated below.",
    )

    b_c02 = read(RUN / "native164/BUILD164.json") or {}
    c02_chk = read(D / "C02_CHECK.json") or {}
    b_c08 = read(RUN / "native164/BUILD164_C08.json") or {}
    c02_eng_cpu = float(
        c02_chk.get("engineering_cpu_s", b_c02.get("build_cpu_seconds", 0.0))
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

    publication = C.rows(C.BACKUP / "PUBLICATION164.jsonl")
    restore = read(C.BACKUP / "RESTORE164.json")
    dedup = read(C.BACKUP / "DEDUP164.json")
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
        schema="origin164_evidence/v1",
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
            unrepaired_diag=read(RUN / "probe164/UNREPAIRED_DIAG164.json"),
            symmetry_check=read(RUN / "probe164/SYMMETRY_CHECK164.json"),
            tt_lifecycle_model=read(RUN / "probe164/TT_LIFECYCLE_MODEL164.json"),
            precision_eb_cal=read(RUN / "probe164/PRECISION_EB_CAL164.json"),
            cls_design=read(RUN / "probe164/CLS_DESIGN164.json"),
            hetero_inventory=read(RUN / "probe164/HETERO_INVENTORY164.json"),
            identity=c02_chk,
            repair_stage1=read(D / "C03_CHECK.json"),
            repair_stage2_and_cls=read(D / "C04_CHECK.json"),
            timing=read(RUN / "timing164/TIMING164.json"),
            regime=read(RUN / "regime164/REGIME164.json"),
            server_audit_g5d=sa,
            evaluation=read(RUN / "learning164/EVAL164_SUMMARY.json"),
            cls_impact_eval=read(RUN / "learning164/IMPACT_EVAL164.json"),
            selection=read(RUN / "learning164/SELECTION164.json"),
            deploy=read(RUN / "deploy164/DEPLOY164.json"),
            deploy_c08=read(RUN / "deploy164/DEPLOY164_C08.json"),
            games=read(RUN / "games164/GAMES164.json"),
            external_probe_segregated=ext_p,
            external_games_segregated=ext_g,
            predictions=read(D / "PREDICTIONS164.json"),
            convergence=read(D / "CONVERGENCE164.json"),
            harness=read(D / "HARNESS_SUMMARY164.json"),
            judgments=C.rows(D / "JUDGMENTS164.jsonl"),
        ),
        drift=C.rows(D / "DRIFT164.jsonl")[-1]
        if C.rows(D / "DRIFT164.jsonl")
        else None,
        p2=dict(
            status="unresolved; not promoted",
            gate="Gomoku7 >= 30% full-NN evaluation reduction plus the original preregistered noninferiority",
        ),
        producer_sha256=C.sha(__file__),
    )
    C.write(D / "EVIDENCE164.json", value)
    print(
        "EVIDENCE164",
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
