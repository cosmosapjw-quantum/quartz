#!/usr/bin/env python3
"""Collect the machine-readable Origin162 evidence (EVIDENCE162.json) from stage checks, receipts and analyses.

Costs are typed: scientific compute (native CPU of every science command: identity, timing, regime, the one-pass
frontier, games; the theory-stage probes; the R02 pilots, superseded runs listed apart; the C03 GPU diagnosis; the C05
entry probes; the C07 order probe) is kept apart from engineering (builds, native test suites) and from publication,
backup and verification cost (PUBLICATION162.jsonl, the restore check). Derived from evidence161.py.
"""

import glob
import gzip
import json
from pathlib import Path

import common162 as C

RUN, D = C.RUN, C.D


def read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def ns(path):
    v = read(path)
    return None if v is None or "allin_cpu_ns" not in v else v["allin_cpu_ns"] / 1e9


def main():
    checks = {}
    for s in C.ORDER:
        for name in (f"{s}_CHECK.json", f"{s}_CORRECTION_CHECK.json"):
            v = read(D / name)
            if v is not None:
                checks[name[:-5]] = dict(pass_=v.get("pass"), sha256=C.sha(D / name))
    commands = {}
    for f in sorted(glob.glob(str(RUN / "cost162/*.json"))):
        v = read(f)
        if "cost" in v and "whole_command_cpu_s" in v["cost"]:
            c = commands.setdefault(
                v["command"], dict(cpu_s=0.0, wall_s=0.0, invocations=0)
            )
            c["cpu_s"] += v["cost"]["whole_command_cpu_s"]
            c["wall_s"] += v["cost"]["wall_s"]
            c["invocations"] += 1
    games = {}
    for f in sorted(glob.glob(str(RUN / "games162/*.json.gz"))):
        with gzip.open(f, "rt") as s:
            g = json.load(s)
        games[g["lane"]] = g["allin_cpu_ns"] / 1e9
    probes = dict(
        R01_entry=ns(RUN / "probe162/ENTRY162.json"),
        R01_entryperf={
            Path(f).name: ns(f)
            for f in sorted(glob.glob(str(RUN / "probe162/entryperf/c*.json")))
            if "_c05" not in f
        },
        C05_entryperf={
            Path(f).name: ns(f)
            for f in sorted(glob.glob(str(RUN / "probe162/entryperf/c*_c05.json")))
        },
        R02_pilot=ns(RUN / "probe162/R02_PILOT162.json"),
        R02_pilot_superseded=dict(
            testroots_disclosed=ns(
                RUN / "probe162/R02_PILOT162_testroots_disclosed.json"
            ),
            v2=ns(RUN / "probe162/R02_PILOT162_v2_superseded.json"),
        ),
        R06_flat_probe="no CPU receipt in FLAT162.json (one short process)",
        C07_order_probe="no CPU receipt (4 s wall, 2,048 fixed-N queries)",
    )
    diag = read(RUN / "diag162/DIAG162_C03.json") or {}

    def total(d):
        return sum(v for v in d.values() if isinstance(v, (int, float)))

    native_commands_s = sum(c["cpu_s"] for c in commands.values())
    probe_s = (
        (probes["R01_entry"] or 0)
        + total(probes["R01_entryperf"])
        + total(probes["C05_entryperf"])
        + (probes["R02_pilot"] or 0)
    )
    superseded_s = total(probes["R02_pilot_superseded"])
    science = dict(
        native_commands=commands,
        native_commands_cpu_s=native_commands_s,
        games_cpu_s=sum(games.values()),
        games_per_lane_cpu_s=games,
        probes=probes,
        probes_cpu_s=probe_s,
        superseded_cpu_s=superseded_s,
        gpu_diagnosis=dict(
            gpu_wall_s=diag.get("gpu_wall_s"),
            host_process_cpu_s=diag.get("process_cpu_s"),
            wall_s=diag.get("wall_s"),
            unit="GPU wall seconds on one RTX 3070; host CPU apart",
        ),
        native_cpu_total_s=native_commands_s + probe_s,
        note="native_cpu_total_s = science command receipts (identity, timing, regime, frontier, games; each "
        "whole-command RUSAGE_SELF+CHILDREN) + receipted probes; games_per_lane_cpu_s repeats the games "
        "command's per-lane parts; the superseded R02 pilot runs and the C03 host CPU are listed apart; "
        "no GPU training ran (C04: P9 refuted)",
    )
    engineering = dict(
        builds=[
            read(RUN / "native162/BUILD162.json"),
            read(RUN / "native162/BUILD162_C08_attempt1.json"),
            read(RUN / "native162/BUILD162_C08.json"),
        ],
        note="release builds and native test runs; not science compute (C08 attempt 1 was not bit-identical; "
        "attempt 2 after the test-only line fix df1e0aec was)",
    )
    publication = C.rows(C.BACKUP / "PUBLICATION162.jsonl")
    backup = dict(
        stages=[p["stage"] for p in publication],
        backup_cpu_s=sum(p.get("backup_cpu_seconds", 0) for p in publication),
        backup_wall_s=sum(p.get("backup_wall_seconds", 0) for p in publication),
        restore=read(C.BACKUP / "RESTORE162.json"),
        dedup=read(C.BACKUP / "DEDUP162.json"),
    )
    value = dict(
        schema="origin162_evidence/v1",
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
            identity=(read(D / "C02_CHECK.json") or {}).get("panel"),
            flat_prior=read(D / "C03_CHECK.json"),
            retraining=read(D / "C04_CHECK.json"),
            timing=read(RUN / "timing162/TIMING162.json"),
            regime=read(RUN / "regime162/REGIME162.json"),
            entry_probe=(read(D / "C05_CHECK.json") or {})
            .get("checks", {})
            .get("probe"),
            frozen=read(RUN / "learning162/FROZEN162.json"),
            frozen_as_published_C06=read(
                RUN / "learning162/FROZEN162_C06_uncorrected.json"
            ),
            students=read(RUN / "learning162/STUDENTS162.json"),
            deploy=read(RUN / "deploy162/DEPLOY162.json"),
            games=read(RUN / "games162/GAMES162.json"),
            predictions=read(D / "PREDICTIONS162.json"),
            convergence=read(D / "CONVERGENCE162.json"),
            harness=read(D / "HARNESS_SUMMARY162.json"),
            judgments=C.rows(D / "JUDGMENTS162.jsonl"),
        ),
        drift=C.rows(D / "DRIFT162.jsonl")[-1]
        if C.rows(D / "DRIFT162.jsonl")
        else None,
        p2=dict(
            status="unresolved; not promoted",
            gate="Gomoku7 >= 30% full-NN evaluation reduction plus the original preregistered noninferiority",
        ),
    )
    C.write(D / "EVIDENCE162.json", value)
    print(
        "EVIDENCE162",
        json.dumps(
            dict(
                stages=list(checks),
                native_cpu_s=science["native_cpu_total_s"],
                games_cpu_s=science["games_cpu_s"],
                superseded_cpu_s=superseded_s,
                gpu_s=science["gpu_diagnosis"]["gpu_wall_s"],
                backup_cpu_s=backup["backup_cpu_s"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
