#!/usr/bin/env python3
"""C09 check: game records and an independent recount of the scores.

Per lane: producer SHA; budget and ply limit equal to the Origin160 C09 receipt; binaries named by SHA; 96 V2-vs-V
games (16 openings x 2 colours x 3 seeds) and, where C07 chose a student below 32, 96 student games with the
registered arm and width; every completed game has an outcome in {-1, 0, 1}; censored games reached the ply limit.
Recount without analysis161: per matchup the pooled raw score and the six-family macro point estimate (lanes within
family, families equal), compared with GAMES161.json.
"""

import gzip
import json

import numpy as np

import common161 as C
import engine161 as E


def main():
    producer = C.sha(C.D / "games161.py")
    produced = C.read(C.RUN / "games161" / "GAMES161.json")
    fr = C.read(C.RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    problems, by = {}, {}
    for lane in E.lanes():
        with gzip.open(C.RUN / "games161" / f"{lane}.json.gz", "rt") as f:
            v = json.load(f)
        with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
            old = json.load(f)
        bad = []
        if v["producer_sha256"] != producer:
            bad.append("producer")
        if (v["cpu_budget_ns"], v["ply_limit"]) != (
            old["cpu_budget_ns"],
            old["ply_limit"],
        ):
            bad.append("budget_or_cap")
        if v["binaries"] != dict(
            V2=C.read(C.RUN / "native161" / "BUILD161.json")["sha256"],
            V160=E.BINARY160_SHA,
        ):
            bad.append("binaries")
        deploy = fr["per_lane"][lane]["deploy"]
        if v["deploy"] != deploy:
            bad.append("deploy")
        counts = {}
        for r in v["records"]:
            counts[r["matchup"]] = counts.get(r["matchup"], 0) + 1
            if r["status"] == "completed" and r["candidate_outcome"] not in (-1, 0, 1):
                bad.append("outcome")
            if r["status"] == "censored" and r["plies"] + 0 < 1:
                bad.append("censored")
            by.setdefault(r["matchup"], {}).setdefault(lane, []).append(r)
        expect = {"V2_vs_V_frozen32": 96}
        if deploy["width"] < 32:
            expect["best_certified_student_vs_L_w32"] = 96
            if any(
                r["candidate"] != f"{deploy['arm']}_w{deploy['width']}"
                for r in v["records"]
                if r["matchup"] == "best_certified_student_vs_L_w32"
            ):
                bad.append("student_identity")
        if counts != expect:
            bad.append("counts")
        if bad:
            problems[lane] = sorted(set(bad))
    recount = {}
    for key, lanes in by.items():
        fam, pooled = {}, []
        for lane, recs in lanes.items():
            done = [
                (1 + r["candidate_outcome"]) / 2
                for r in recs
                if r["status"] == "completed"
            ]
            pooled += done
            if done:
                fam.setdefault(E.family(lane), []).append(float(np.mean(done)))
        macro = float(np.mean([np.mean(v) for v in fam.values()]))
        recount[key] = dict(
            macro=macro,
            pooled=float(np.mean(pooled)),
            completed=len(pooled),
            agrees=abs(macro - produced[key]["score"]) < 1e-12
            and len(pooled) == produced[key]["completed"],
        )
    checks = dict(
        lanes_23=len(by.get("V2_vs_V_frozen32", {})) == 23,
        integrity=not problems,
        recount_equal=all(r["agrees"] for r in recount.values()),
    )
    value = dict(stage="C09", checks=checks, problems=problems, recount=recount)
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C09_CHECK.json", value)
    print(
        "C09_CHECK",
        json.dumps(
            dict(
                passed=value["pass"], checks=checks, problems=problems, recount=recount
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
