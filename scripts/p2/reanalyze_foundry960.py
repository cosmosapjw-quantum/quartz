#!/usr/bin/env python3
"""Re-analysis of the foundry 960-game confirmatory factorial (2026-08-18).

Input: results/metacontroller_factorial_runs/factorial-confirmatory-frontier-r2-20260818/games.jsonl
(read-only).  Questions:
  1. How many *distinct* games are there once deterministic replicates
     (identical training seeds) are collapsed?
  2. What is the runtime (M01 - M00) score contrast and the compute reduction
     when the unit of independence is the opening (16) or the opening family
     (name prefix: corner/wing/knight/parallel/diag)?
  3. Does the quality non-inferiority claim (margin 0.05) survive?
A game fingerprint is (block, opening, game index, score, both agents'
nn_evals_per_move, root_visits_per_move); identical fingerprints across the
three training seeds are counted as one observation.
"""

from __future__ import annotations

import collections
import json
import random
import sys


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cell_of(agent):
    return agent.split("_")[0]


def fingerprint(r):
    b, w = r["black_telemetry"], r["white_telemetry"]
    return (
        r["block_id"].split("__", 2)[-1],
        r["opening_id"],
        r["game_id"].rsplit("__", 1)[-1],
        r["black_agent_id"].split("_")[0],
        r["white_agent_id"].split("_")[0],
        r["score_black"],
        round(b["nn_evals_per_move"], 9),
        round(w["nn_evals_per_move"], 9),
        round(b["root_visits_per_move"], 9),
        round(w["root_visits_per_move"], 9),
    )


def family(opening_group):
    name = opening_group.replace("heldout_", "")
    return name.rsplit("_", 1)[0]


def boot(units, stat, n=4000, seed=2026):
    rng = random.Random(seed)
    keys = list(units)
    vals = sorted(
        stat([units[keys[rng.randrange(len(keys))]] for _ in keys]) for _ in range(n)
    )
    q = lambda a: vals[min(len(vals) - 1, max(0, int(a * len(vals))))]  # noqa: E731
    return q(0.025), q(0.975), q(0.05)


def main(path):
    rows = load(path)
    out = {"games_total": len(rows)}
    # 1. replicate structure
    by_seed = collections.defaultdict(set)
    for r in rows:
        by_seed[r["training_seed"]].add(fingerprint(r))
    seeds = sorted(by_seed)
    out["seeds"] = seeds
    out["games_per_seed"] = {s: len(v) for s, v in by_seed.items()}
    inter = set.intersection(*by_seed.values())
    out["fingerprints_identical_across_all_seeds"] = len(inter)
    out["distinct_fingerprints"] = len(set.union(*by_seed.values()))
    # cells with identical play: compare M00 vs M10 and M01 vs M11 primary blocks
    prim = collections.defaultdict(dict)
    for r in rows:
        blk = r["block_id"].split("__", 2)[-1]
        if not blk.startswith("PRIMARY_"):
            continue
        cell = blk.split("_")[1]
        g = r["game_id"].rsplit("__", 1)[-1]
        cell_is_black = r["black_agent_id"] != "ANCHOR"
        tel = r["black_telemetry"] if cell_is_black else r["white_telemetry"]
        anc = r["white_telemetry"] if cell_is_black else r["black_telemetry"]
        score = r["score_black"] if cell_is_black else 1.0 - r["score_black"]
        prim[cell][(r["training_seed"], r["opening_id"], g)] = {
            "score": score,
            "ec": tel["nn_evals_per_move"],
            "anchor_ec": anc["nn_evals_per_move"],
            "opening": r["opening_id"],
            "family": family(r["opening_group_id"]),
        }
    same = {}
    for a, b in (("M00", "M10"), ("M01", "M11")):
        keys = set(prim[a]) & set(prim[b])
        same[f"{a}=={b}"] = sum(prim[a][k] == prim[b][k] for k in keys) / max(
            1, len(keys)
        )
    out["primary_cell_identity_fraction"] = same
    # 2. runtime contrast, one seed suffices if replicates are identical; we use all
    # seeds but cluster at opening / family level so replicates cannot add precision.
    for level in ("opening", "family"):
        units = collections.defaultdict(lambda: {"M00": [], "M01": []})
        for cell in ("M00", "M01"):
            for k, v in prim[cell].items():
                units[v[level]][cell].append(v)

        def diff(sample):
            s1 = [x["score"] for u in sample for x in u["M01"]]
            s0 = [x["score"] for u in sample for x in u["M00"]]
            return sum(s1) / len(s1) - sum(s0) / len(s0)

        def score_m01(sample):
            s1 = [x["score"] for u in sample for x in u["M01"]]
            return sum(s1) / len(s1)

        def ec_ratio(sample):
            e1 = [x["ec"] for u in sample for x in u["M01"]]
            e0 = [x["ec"] for u in sample for x in u["M00"]]
            return (sum(e1) / len(e1)) / (sum(e0) / len(e0))

        all_u = list(units.values())
        lo, hi, lb = boot(units, diff)
        slo, shi, slb = boot(units, score_m01)
        rlo, rhi, _ = boot(units, ec_ratio)
        out[f"by_{level}"] = {
            "clusters": len(units),
            "runtime_score_diff_M01_minus_M00": diff(all_u),
            "diff_ci95": (lo, hi),
            "diff_lb95_one_sided": lb,
            "score_M01_vs_anchor": score_m01(all_u),
            "score_ci95": (slo, shi),
            "score_lb95_one_sided": slb,
            "noninferior_at_0.05": slb > 0.45,
            "ec_ratio_M01_over_M00": ec_ratio(all_u),
            "ec_ratio_ci95": (rlo, rhi),
        }
    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main(sys.argv[1])
