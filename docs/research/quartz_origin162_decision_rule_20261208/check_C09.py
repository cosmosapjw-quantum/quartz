#!/usr/bin/env python3
"""Independent check of C09 (games at equal CPU per move): per matchup, the point score recomputed from the raw game
records (completed games, (1 + outcome)/2, lane means -> family means -> six-family mean), the game and status
counts, the per-move entry over the budget, and the P3c verdict; the C09 gate update (G6, students) read from
DEPLOY162.json and compared with the R08 rule (C09 can only lower a level). Writes pending_stage_drafts/C09_CHECK.json."""

import gzip
import json

import numpy as np

import common162 as C
import engine162 as E


def main():
    games = C.read(E.RUN / "games162" / "GAMES162.json")
    per, counts, entry = {}, {}, {}
    for f in sorted((E.RUN / "games162").glob("*.json.gz")):
        with gzip.open(f, "rt") as s:
            g = json.load(s)
        for r in g["records"]:
            key = r["matchup"]
            c = counts.setdefault(key, dict(games=0, completed=0, censored=0, void=0))
            c["games"] += 1
            c[r["status"]] = c.get(r["status"], 0) + 1
            if r["status"] == "completed":
                per.setdefault(key, {}).setdefault(g["lane"], []).append(
                    (1 + r["candidate_outcome"]) / 2
                )
            e = entry.setdefault(
                key,
                dict(
                    candidate=[], baseline=[], over_c=0, over_b=0, moves_c=0, moves_b=0
                ),
            )
            e["candidate"].append(
                r["entry_median_ns"]["candidate"] / g["cpu_budget_ns"]
            )
            e["baseline"].append(r["entry_median_ns"]["baseline"] / g["cpu_budget_ns"])
            e["over_c"] += r["entry_over_budget_moves"]["candidate"]
            e["over_b"] += r["entry_over_budget_moves"]["baseline"]
    problems, out = [], {}
    for key, lanes in sorted(per.items()):
        fam = {}
        for lane, v in lanes.items():
            fam.setdefault(E.family(lane), []).append(float(np.mean(v)))
        point = float(np.mean([np.mean(v) for v in fam.values()]))
        if abs(point - games[key]["score"]) > 1e-12:
            problems.append(("score", key))
        for k in ("games", "completed", "censored", "void"):
            if counts[key].get(k, 0) != games[key][k]:
                problems.append(("count", key, k))
        e = entry[key]
        out[key] = dict(
            score=point,
            ci95=games[key]["ci95"],
            counts=counts[key],
            entry_median_over_budget=dict(
                candidate=float(np.median(e["candidate"])),
                baseline=float(np.median(e["baseline"])),
            ),
            moves_with_entry_over_budget=dict(
                candidate=e["over_c"], baseline=e["over_b"]
            ),
        )
    g = games.get("V3_vs_V2_frozen32")
    out["P3c"] = None if g is None else bool(g["score"] >= 0.5 and g["ci95"][0] >= 0.45)
    dep = C.read(E.RUN / "deploy162" / "DEPLOY162.json")
    c08 = C.read(E.RUN / "deploy162" / "DEPLOY162_C08.json")
    order = ("D0", "D1", "D2", "D3")
    for s in ("hybrid", "V3"):
        if order.index(dep["subjects"][s]["level"]) > order.index(
            c08["subjects"][s]["level"]
        ):
            problems.append(("raised", s))
    out["levels_C08"] = {s: v["level"] for s, v in c08["subjects"].items()}
    out["levels_C09"] = {s: v["level"] for s, v in dep["subjects"].items()}
    out["student_levels"] = dict(C08=c08["student_levels"], C09=dep["student_levels"])
    final = dict(stage="C09", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C09_CHECK.json", final)
    print("C09_CHECK", json.dumps(dict(passed=not problems, problems=problems)))
    print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    main()
