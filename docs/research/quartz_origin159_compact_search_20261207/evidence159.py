#!/usr/bin/env python3
"""Collect the machine-readable Origin159 evidence (EVIDENCE159.json) from stage checks and receipts.

Costs are typed: scientific compute (native CPU of generation, references, pair teachers,
evaluation, games, head panels, timing, regime panel; GPU training) is kept apart from
publication/backup/verification cost (PUBLICATION159.jsonl, restore check).
"""

import glob
import json
from pathlib import Path

import common159 as C

RUN, D, OUT = C.RUN, C.D, C.RUN / "learning159"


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
    for f in sorted(glob.glob(str(RUN / "cost159/*.json"))):
        v = read(f)
        c = commands.setdefault(
            v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
        )
        c["cpu_s"] += v["cost"]["whole_command_cpu_s"]
        c["wall_s"] += v["cost"]["wall_s"]
        c["invocations"] += 1
    science = dict(commands=commands)
    train = [read(f)["cost"] for f in glob.glob(str(OUT / "models/*/TRAIN159.json"))]
    science["gpu_training"] = dict(
        gpu_wall_s=sum(t["wall_seconds"] for t in train),
        process_cpu_s=sum(t["process_cpu_seconds"] for t in train),
    )
    for name, path, key in (
        (
            "head_fixed_panel",
            RUN / "head159/FIXED_PANEL159.json",
            "whole_panel_child_cpu_seconds",
        ),
        (
            "head_cpu_panel",
            RUN / "head159/CPU_PANEL159.json",
            "whole_panel_child_cpu_seconds",
        ),
        (
            "timing_kernel",
            RUN / "timing159/kernel/TIMING159.json",
            "native_cpu_seconds",
        ),
        ("timing_width", RUN / "timing159/width/TIMING159.json", "native_cpu_seconds"),
        ("regime_panel", RUN / "regime159/REGIME159.json", "native_cpu_seconds"),
    ):
        v = read(path)
        science[name] = v.get(key) if v else None
    for name in ("FD_GATE159.json", "FD_GATE159_softplus.json"):
        v = read(RUN / "fd_gate159" / name)
        science["gpu_" + name.replace(".json", "")] = (
            dict(wall_s=v["wall_seconds"]) if v else None
        )
    publication = C.rows(C.BACKUP / "PUBLICATION159.jsonl")
    backup = dict(
        stages=[p["stage"] for p in publication],
        backup_cpu_s=sum(p.get("backup_cpu_seconds", 0) for p in publication),
        backup_wall_s=sum(p.get("backup_wall_seconds", 0) for p in publication),
        restore=read(C.BACKUP / "RESTORE159.json"),
    )
    analysis = read(OUT / "ANALYSIS159.json") or {}
    value = dict(
        schema="origin159_evidence/v1",
        branch=C.BRANCH,
        parent=C.PARENT,
        head=C.git("rev-parse", "HEAD"),
        remote_head=C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0],
        stage_checks=checks,
        publication=publication,
        science_cost=science,
        backup_cost=backup,
        results=dict(
            m1=analysis.get("M1_equal_iterations_vs_w32_student"),
            m2=analysis.get("M2_equal_cpu_vs_w32_student"),
            students_vs_frozen32=analysis.get("students_vs_frozen32"),
            games=analysis.get("games"),
            target_arms=analysis.get("target_arms"),
            r08=analysis.get("R08_audit"),
            head=read(RUN / "head159/HEAD_ANALYSIS159.json"),
            kernel=(read(RUN / "timing159/kernel/TIMING159.json") or {}).get("macro"),
            width_timing=(read(RUN / "timing159/width/TIMING159.json") or {}).get(
                "macro"
            ),
            regime=(read(RUN / "regime159/REGIME159.json") or {}).get("summary"),
            review=read(OUT / "REVIEW159.json"),
            harness=read(D / "HARNESS_SUMMARY159.json"),
        ),
        drift=C.rows(D / "DRIFT159.jsonl")[-1]
        if C.rows(D / "DRIFT159.jsonl")
        else None,
        p2=dict(
            status="unresolved; not promoted",
            gate="Gomoku7 >= 30% full-NN evaluation reduction plus the original preregistered noninferiority",
        ),
    )
    C.write(D / "EVIDENCE159.json", value)
    print(
        "EVIDENCE159",
        json.dumps(
            dict(
                stages=list(checks),
                commands=commands,
                backup_cpu_s=backup["backup_cpu_s"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
