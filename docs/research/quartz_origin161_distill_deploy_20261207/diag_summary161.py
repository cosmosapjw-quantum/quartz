#!/usr/bin/env python3
"""Recompute every number that C09.md section 4 cites from the raw diagnostic files, and write
RUN/games161/DIAG161_C09.json (counts, medians and CPU cost of each probe; science compute, typed separately)."""

import collections
import glob
import gzip
import json
import statistics as st

import engine161 as E

G = E.RUN / "games161"


def moves(files, arm):
    return [
        x
        for f in files
        for g in json.load(open(f))["games"]
        for x in g["moves"]
        if x["arm"] == arm
    ]


def score(path):
    d = json.load(open(path))
    done = [g for g in d["games"] if g["status"] == "completed"]
    return (
        len(done),
        sum((1 + g["candidate_outcome"]) / 2 for g in done) / max(1, len(done)),
        d["allin_cpu_ns"],
    )


def main():
    out, cpu = {}, 0
    n, s, c = score(G / "diag_go5_cn.json")
    out["replay_first"] = dict(completed=n, v2_score=s)
    cpu += c
    budget = json.load(open(G / "diag_go5_cn.json"))["budget_ns"]
    conc = {}
    for copies in (1, 8, 16):
        files = sorted(glob.glob(str(G / f"diag_go5_cn_c{copies}_*.json")))
        per = [score(f) for f in files]
        cpu += sum(p[2] for p in per)
        row = dict(
            copies=len(files),
            completed=sum(p[0] for p in per),
            v2_scores=[p[1] for p in per],
            v2_score_mean=sum(p[1] for p in per) / len(per),
        )
        for arm in ("V2", "V160"):
            m = moves(files, arm)
            row[arm] = dict(
                moves=len(m),
                entry_over_budget_median=st.median(x["init_ns"] / budget for x in m),
                simulations_median=st.median(x["iterations"] for x in m),
                zero_simulation_moves=sum(x["iterations"] == 0 for x in m),
                one_simulation_moves=sum(x["iterations"] == 1 for x in m),
                pass_moves=sum(x["move"] == 25 for x in m),
            )
        conc[str(copies)] = row
    out["concurrency"] = conc
    main_run = json.load(gzip.open(G / "go5_cn.json.gz", "rt"))
    out["main_run_go5_cn"] = {
        str(sd): dict(
            completed=sum(
                r["status"] == "completed"
                for r in main_run["records"]
                if r["seed"] == sd
            ),
            v2_score=sum(
                (1 + r["candidate_outcome"]) / 2
                for r in main_run["records"]
                if r["seed"] == sd and r["status"] == "completed"
            )
            / max(
                1,
                sum(
                    r["status"] == "completed"
                    for r in main_run["records"]
                    if r["seed"] == sd
                ),
            ),
        )
        for sd in main_run["seeds"]
    }
    sm = json.load(open(G / "diag_smalln_go5_cn.json"))
    cpu += sm["allin_cpu_ns"]
    argmax = lambda r: max(
        r["v160_zero"]["evaluation"]["policy"], key=lambda p: p["prob"]
    )["move_id"]
    argmin = lambda r: min(
        r["v160_zero"]["evaluation"]["policy"], key=lambda p: p["prob"]
    )["move_id"]
    out["smalln_go5_cn"] = dict(
        positions=len(sm["rows"]),
        v2_N1_is_prior_argmax=sum(r["v2_N1"]["move"] == argmax(r) for r in sm["rows"]),
        v160_zero_is_prior_argmin=sum(
            r["v160_zero"]["move"] == argmin(r) for r in sm["rows"]
        ),
    )
    ties = json.load(open(G / "diag_ties.json"))
    cpu += ties["allin_cpu_ns"]
    agg = {}
    for n in (32, 128):
        rows = [r for lane in ties["rows"].values() for r in lane]
        tied = [r[f"N{n}"] for r in rows if r[f"N{n}"]["tied"] > 1]
        agg[str(n)] = dict(
            positions=len(rows),
            tied=len(tied),
            tied_with_distinct_priors=sum(
                max(t["tied_priors"]) - min(t["tied_priors"]) > 1e-6 for t in tied
            ),
            chosen_lowest_prior_in_tie=sum(
                t["chosen_rank_in_tie"] == len(t["tied_priors"]) - 1 for t in tied
            ),
            per_lane={
                lane: sum(r[f"N{n}"]["tied"] > 1 for r in v)
                for lane, v in ties["rows"].items()
            },
            one_visit_full_ties={
                lane: sum(
                    r[f"N{n}"]["tied"] == n and r[f"N{n}"]["top_visits"] == 1 for r in v
                )
                for lane, v in ties["rows"].items()
            },
        )
    rows = [r for lane in ties["rows"].values() for r in lane]
    agg["zero"] = dict(
        positions=len(rows),
        prior_argmin=sum(r["zero"]["is_argmin"] for r in rows),
        prior_argmax=sum(r["zero"]["is_argmax"] for r in rows),
    )
    out["ties"] = agg
    out["science_cpu_seconds"] = cpu / 1e9
    out["producers"] = {
        p: E.sha(p)
        for p in ("diag_go5_161.py", "diag_smalln_161.py", "diag_ties_161.py", __file__)
    }
    E.write(G / "DIAG161_C09.json", dict(schema="origin161_c09_diagnostics/v1", **out))
    print(
        "DIAG161",
        json.dumps(
            {
                k: out[k]
                for k in ("replay_first", "smalln_go5_cn", "science_cpu_seconds")
            }
        ),
        json.dumps(
            {
                k: {
                    kk: vv
                    for kk, vv in v.items()
                    if kk not in ("per_lane", "one_visit_full_ties")
                }
                for k, v in agg.items()
            }
        ),
    )
    for k, v in conc.items():
        print(
            "CONC",
            k,
            round(v["v2_score_mean"], 3),
            v["completed"],
            json.dumps(v["V2"]),
            json.dumps(v["V160"]),
        )


if __name__ == "__main__":
    main()
