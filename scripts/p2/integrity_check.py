#!/usr/bin/env python3
"""Integrity summary over every p2bench JSONL under results_p2/.

Per file: games, searched moves, illegal moves, censored searches (server
restarts), moves whose physical NN rows differ from the engine's logical
evaluator calls, and the arm manifest hashes.  Output JSON on stdout.
"""
from __future__ import annotations

import collections
import glob
import json
import sys


def main(root="results_p2"):
    out = {}
    tot = collections.Counter()
    for f in sorted(glob.glob(f"{root}/*/*.jsonl")):
        c = collections.Counter()
        man = collections.defaultdict(set)
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                c["games"] += 1
                man[r["x"]].add(r["x_manifest"])
                man[r["y"]].add(r["y_manifest"])
                for m in r["moves"]:
                    c["moves"] += 1
                    c["illegal"] += int(bool(m.get("illegal")))
                    c["server_restart"] += int(bool(m.get("server_restart")))
                    if int(m.get("rows") or 0) != int(m.get("ec") or 0):
                        c["rows_ne_ec"] += 1
        out[f] = dict(c, manifests={k: sorted(v) for k, v in man.items()})
        tot.update(c)
    out["_total"] = dict(tot)
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main(*sys.argv[1:])
