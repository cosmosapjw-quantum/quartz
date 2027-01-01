#!/usr/bin/env python3
"""Collect the machine-readable Origin160 evidence (EVIDENCE160.json) from stage checks and receipts.

Costs are typed: scientific compute (native CPU of the identity panel, generation, references,
temperature panels, timing, equal-CPU panel, frontier evaluation, regime panel, games; GPU training)
is kept apart from publication/backup/verification cost (PUBLICATION160.jsonl, restore check).
"""

import glob
import json
from pathlib import Path

import common160 as C

RUN, D, OUT = C.RUN, C.D, C.RUN / "learning160"


def read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    checks = {}
    for s in C.ORDER:
        v = read(D / f"{s}_CHECK.json")
        if v is not None:
            checks[s] = dict(pass_=v.get("pass"), sha256=C.sha(D / f"{s}_CHECK.json"))
    commands = {}
    for f in sorted(glob.glob(str(RUN / "cost160/*.json"))):
        v = read(f)
        if "cost" in v:
            c = commands.setdefault(
                v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
            )
            c["cpu_s"] += v["cost"]["whole_command_cpu_s"]
            c["wall_s"] += v["cost"]["wall_s"]
            c["invocations"] += 1
    gpu = [read(f) for f in sorted(glob.glob(str(RUN / "cost160/train-*.json")))]
    science = dict(
        native_commands=commands,
        native_cpu_total_s=sum(c["cpu_s"] for c in commands.values()),
        gpu_training=dict(
            gpu_wall_s=sum(g["wall_s"] for g in gpu),
            host_process_cpu_s=sum(g["process_cpu_s"] for g in gpu),
            invocations=len(gpu),
        ),
        theory_checks_note="R-stage checks recompute from recorded files; perf profile R01 recorded in PERF160.json",
        perf_profile_native_cpu_s=(read(D / "R01_CHECK.json") or {}).get(
            "profile_native_cpu_seconds"
        ),
    )
    publication = C.rows(C.BACKUP / "PUBLICATION160.jsonl")
    backup = dict(
        stages=[p["stage"] for p in publication],
        backup_cpu_s=sum(p.get("backup_cpu_seconds", 0) for p in publication),
        backup_wall_s=sum(p.get("backup_wall_seconds", 0) for p in publication),
        restore=read(C.BACKUP / "RESTORE160.json"),
    )
    a = OUT / "analysis"
    value = dict(
        schema="origin160_evidence/v1",
        branch=C.BRANCH,
        parent=C.PARENT,
        head=C.git("rev-parse", "HEAD"),
        remote_head=C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0],
        stage_checks=checks,
        publication=publication,
        science_cost=science,
        backup_cost=backup,
        results=dict(
            identity=(read(RUN / "identity160/IDENTITY160.json") or {}).get("arms"),
            timing=read(a / "TIMING160.json"),
            equal_cpu=read(a / "EQUALCPU160.json"),
            learning=read(a / "LEARNING160.json"),
            temperature=dict(
                selection=read(OUT / "temperature/TAU160.json"),
                test=read(a / "TEMPERATURE160.json"),
            ),
            frontier=read(OUT / "frontier/FRONTIER160.json"),
            regime=read(a / "REGIME160.json"),
            games=read(a / "GAMES160.json"),
            harness=read(D / "HARNESS_SUMMARY160.json"),
        ),
        drift=C.rows(D / "DRIFT160.jsonl")[-1]
        if C.rows(D / "DRIFT160.jsonl")
        else None,
        p2=dict(
            status="unresolved; not promoted",
            gate="Gomoku7 >= 30% full-NN evaluation reduction plus the original preregistered noninferiority",
        ),
    )
    C.write(D / "EVIDENCE160.json", value)
    print(
        "EVIDENCE160",
        json.dumps(
            dict(
                stages=list(checks),
                native_cpu_s=science["native_cpu_total_s"],
                gpu_s=science["gpu_training"]["gpu_wall_s"],
                backup_cpu_s=backup["backup_cpu_s"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
