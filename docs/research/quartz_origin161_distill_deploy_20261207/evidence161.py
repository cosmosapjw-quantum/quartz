#!/usr/bin/env python3
"""Collect the machine-readable Origin161 evidence (EVIDENCE161.json) from stage checks, receipts and analyses.

Costs are typed: scientific compute (native CPU of every science command: unlabelled extraction, identity,
regime, timing, frontier, games, theory-stage probes; GPU training of the pilots and of C04, including the
superseded first C04 attempt) is kept apart from engineering (builds, native tests) and from publication,
backup and verification cost (PUBLICATION161.jsonl, the restore check).
"""

import glob
import json
from pathlib import Path

import common161 as C

RUN, D = C.RUN, C.D


def read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    checks = {}
    for s in C.ORDER:
        v = read(D / f"{s}_CHECK.json")
        if v is not None:
            checks[s] = dict(pass_=v.get("pass"), sha256=C.sha(D / f"{s}_CHECK.json"))
    commands, gpu = {}, []
    for f in sorted(glob.glob(str(RUN / "cost161/*.json"))):
        v = read(f)
        if "cost" in v and "whole_command_cpu_s" in v["cost"]:
            c = commands.setdefault(
                v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
            )
            c["cpu_s"] += v["cost"]["whole_command_cpu_s"]
            c["wall_s"] += v["cost"]["wall_s"]
            c["invocations"] += 1
        elif str(v.get("command", "")).startswith("train161"):
            gpu.append(
                dict(
                    file=Path(f).name,
                    tag=v.get("tag"),
                    wall_s=v["wall_s"],
                    process_cpu_s=v["process_cpu_s"],
                )
            )
    c04 = read(D / "C04_CHECK.json") or {}
    unlabelled = [
        read(f)
        for f in sorted(glob.glob(str(RUN / "learning161/unlabeled/*/U161.json")))
    ]
    science = dict(
        native_commands=commands,
        native_cpu_total_s=sum(c["cpu_s"] for c in commands.values()),
        unlabelled_extraction_cpu_s=sum(u["allin_cpu_ns"] for u in unlabelled) / 1e9,
        gpu_training=dict(
            invocations=gpu,
            gpu_wall_s=sum(g["wall_s"] for g in gpu),
            host_process_cpu_s=sum(g["process_cpu_s"] for g in gpu),
            c04_attempt1_superseded_gpu_s=c04.get("gpu_attempt1_superseded_s"),
            unit="GPU wall seconds on one RTX 3070; host CPU recorded separately",
        ),
    )
    diag = read(RUN / "games161/DIAG161_C09.json") or {}
    science["c09_diagnostics_cpu_s"] = diag.get("science_cpu_seconds", 0.0)
    science["native_cpu_with_diagnostics_s"] = (
        science["native_cpu_total_s"] + science["c09_diagnostics_cpu_s"]
    )
    science["gpu_wall_including_superseded_s"] = science["gpu_training"][
        "gpu_wall_s"
    ] + (science["gpu_training"]["c04_attempt1_superseded_gpu_s"] or 0.0)
    science["note"] = (
        "native_cpu_total_s counts every science command receipt (the unlabelled extraction included; "
        "unlabelled_extraction_cpu_s repeats its in-process part); the C09 diagnostics are added from "
        "DIAG161_C09.json; gpu_wall_s excludes the superseded first C04 attempt, listed beside it"
    )
    engineering = dict(
        builds=[
            read(RUN / "native161/BUILD161.json"),
            read(RUN / "native161/BUILD161_C08.json"),
        ],
        note="release builds and native test runs; not science compute",
    )
    publication = C.rows(C.BACKUP / "PUBLICATION161.jsonl")
    backup = dict(
        stages=[p["stage"] for p in publication],
        backup_cpu_s=sum(p.get("backup_cpu_seconds", 0) for p in publication),
        backup_wall_s=sum(p.get("backup_wall_seconds", 0) for p in publication),
        restore=read(C.BACKUP / "RESTORE161.json"),
        dedup=read(C.BACKUP / "DEDUP161.json"),
    )
    value = dict(
        schema="origin161_evidence/v1",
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
            identity=(read(D / "C02_CHECK.json") or {}).get("identity"),
            unlabelled=(read(D / "C03_CHECK.json") or {}).get("lanes"),
            training=dict(
                gpu_wall_s=c04.get("gpu_total_s"),
                macro_selection_rows=c04.get("macro_selection_rows"),
            ),
            timing=read(RUN / "timing161/TIMING161.json"),
            regime=read(RUN / "regime161/REGIME161.json"),
            frontier=read(RUN / "learning161/frontier161/FRONTIER161.json"),
            deploy=read(RUN / "deploy161/DEPLOY161.json"),
            games=read(RUN / "games161/GAMES161.json"),
            predictions=read(D / "PREDICTIONS161.json"),
            convergence=read(D / "CONVERGENCE161.json"),
            harness=read(D / "HARNESS_SUMMARY161.json"),
            judgments=C.rows(D / "JUDGMENTS161.jsonl"),
        ),
        drift=C.rows(D / "DRIFT161.jsonl")[-1]
        if C.rows(D / "DRIFT161.jsonl")
        else None,
        p2=dict(
            status="unresolved; not promoted",
            gate="Gomoku7 >= 30% full-NN evaluation reduction plus the original preregistered noninferiority",
        ),
    )
    C.write(D / "EVIDENCE161.json", value)
    print(
        "EVIDENCE161",
        json.dumps(
            dict(
                stages=list(checks),
                native_cpu_s=science["native_cpu_total_s"],
                native_cpu_with_diagnostics_s=science["native_cpu_with_diagnostics_s"],
                gpu_s=science["gpu_training"]["gpu_wall_s"],
                gpu_including_superseded_s=science["gpu_wall_including_superseded_s"],
                backup_cpu_s=backup["backup_cpu_s"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
