#!/usr/bin/env python3
"""C09 sensitivity: the protocol run (8 workers beside the C08 build) against the low-load replicate (2 workers, after
the protocol run) on the same eight entry-dominated lanes, per matchup: score with the Origin160/161 estimator
restricted to those lanes (families present only), per-lane raw scores, the baseline's median entry over the move
budget and the candidate/baseline iteration ratio. Writes RUN/games162_lowload/LOWLOAD_COMPARE162.json."""

import gzip
import json

import numpy as np

import analysis162 as A
import engine162 as E

LANES = (
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "gomoku7",
    "gomoku9",
    "gravity_connect4",
    "hex5",
    "tictactoe",
)


def load(folder):
    by = {}
    for lane in LANES:
        path = E.RUN / folder / f"{lane}.json.gz"
        with gzip.open(path, "rt") as s:
            v = json.load(s)
        for r in v["records"]:
            cell = by.setdefault(r["matchup"], {}).setdefault(
                lane, ([], v["cpu_budget_ns"])
            )
            cell[0].append(r)
    return by


def summarize(by, tag):
    out = {}
    for key, lanes in sorted(by.items()):
        items, per_lane = {}, {}
        for lane, (recs, budget) in sorted(lanes.items()):
            done = [r for r in recs if r["status"] == "completed"]
            per_lane[lane] = dict(
                completed=len(done),
                games=len(recs),
                score=float(np.mean([(1 + r["candidate_outcome"]) / 2 for r in done]))
                if done
                else None,
                baseline_entry_over_budget=float(
                    np.median([r["entry_median_ns"]["baseline"] for r in recs])
                )
                / budget,
                candidate_entry_over_budget=float(
                    np.median([r["entry_median_ns"]["candidate"] for r in recs])
                )
                / budget,
                iterations_ratio=sum(r["iterations"]["candidate"] for r in recs)
                / max(1, sum(r["iterations"]["baseline"] for r in recs)),
            )
            if done:
                items[lane] = A.Boot(
                    [f"{r['seed']}:{r['opening']}" for r in done],
                    f"games:{tag}:{key}:{lane}",
                )([(1 + r["candidate_outcome"]) / 2 for r in done])
        m = A.macro(items)
        out[key] = dict(
            score=m["value"], ci95=m["ci95"], families=m["families"], per_lane=per_lane
        )
    return out


def composite():
    """Every-lane estimate with the eight entry-dominated lanes taken from the low-load replicate and the other fifteen
    from the protocol run (a sensitivity of G6 / P3c, not the frozen criterion)."""
    out = {}
    for key in (
        "V3_vs_V2_frozen32",
        "V2hybrid_vs_V2_frozen32",
        "student_V3_vs_L_w32_V3",
    ):
        items = {}
        for lane in E.lanes():
            folder = "games162_lowload" if lane in LANES else "games162"
            with gzip.open(E.RUN / folder / f"{lane}.json.gz", "rt") as s:
                v = json.load(s)
            done = [
                r
                for r in v["records"]
                if r["matchup"] == key and r["status"] == "completed"
            ]
            if done:
                items[lane] = A.Boot(
                    [f"{r['seed']}:{r['opening']}" for r in done],
                    f"games:composite:{key}:{lane}",
                )([(1 + r["candidate_outcome"]) / 2 for r in done])
        m = A.macro(items)
        out[key] = dict(
            score=m["value"],
            ci95=m["ci95"],
            families=m["families"],
            lanes_used=m["lanes_used"],
        )
    return out


def main():
    value = dict(
        schema="origin162_lowload_compare/v1",
        lanes=list(LANES),
        protocol=summarize(load("games162"), "protocol-subset"),
        lowload=summarize(load("games162_lowload"), "lowload"),
        composite_every_lane=composite(),
        note="families present: go (3 lanes), gomoku (2), connect4, hex, tictactoe; chess has no entry-dominated lane",
    )
    E.write(E.RUN / "games162_lowload" / "LOWLOAD_COMPARE162.json", value)
    for key in value["protocol"]:
        p, l = value["protocol"][key], value["lowload"].get(key)
        print(
            "LOWLOAD162",
            key,
            round(p["score"], 4),
            [round(x, 4) for x in p["ci95"]],
            "->",
            None
            if l is None
            else (round(l["score"], 4), [round(x, 4) for x in l["ci95"]]),
        )


if __name__ == "__main__":
    main()
