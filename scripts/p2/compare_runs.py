#!/usr/bin/env python3
"""Move-sequence identity between p2bench runs keyed by (model, opening, x_black).

Used for (a) determinism of the single-thread A1 path (run vs repeated run) and
(b) decision identity of the exact lock in the real runtime (L_t1 vs A1_t1
games must equal A1_t1 vs A1_t1 games if every searched decision is equal).
Also reports the evaluator calls each side spent.
"""

import json
import sys


def load(path):
    out = {}
    for line in open(path):
        g = json.loads(line)
        out[(g["model"], g["opening_id"], g["x_black"])] = g
    return out


def main(a, b):
    ga, gb = load(a), load(b)
    keys = sorted(set(ga) & set(gb))
    same = 0
    first_diff = []
    ec = {"a_X": 0, "b_X": 0, "a_Y": 0, "b_Y": 0}
    moves = {"a_X": 0, "b_X": 0}
    for k in keys:
        ma = [m["best"] for m in ga[k]["moves"]]
        mb = [m["best"] for m in gb[k]["moves"]]
        if ma == mb:
            same += 1
        elif len(first_diff) < 5:
            i = next(
                (j for j, (x, y) in enumerate(zip(ma, mb)) if x != y),
                min(len(ma), len(mb)),
            )
            first_diff.append((k, i, ma[: i + 1], mb[: i + 1]))
        for tag, g in (("a", ga[k]), ("b", gb[k])):
            ec[f"{tag}_X"] += g["agg"]["X"]["ec"]
            ec[f"{tag}_Y"] += g["agg"]["Y"]["ec"]
            moves[f"{tag}_X"] += g["agg"]["X"]["moves"]
    print(
        json.dumps(
            {
                "pairs": len(keys),
                "identical_games": same,
                "first_diffs": first_diff,
                "evaluator_calls": ec,
                "x_moves": moves,
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
