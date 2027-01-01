#!/usr/bin/env python3
"""Held-out 4-ply openings for the P2 held-out confirmatory test.

A held-out opening is a position with two black and two white stones (black
to move), D4-canonical (same ``canonical`` as the 2-ply bank), drawn with a
fixed seed, such that its canonical form never occurs as the 4-stone position
of any game recorded under ``results_p2/``: every paired comparison of the
development, confirmation, transfer, M1 and comparator runs, and the C3L@64
self-play games on which the EXIT1 evaluator was trained.  Every recorded
game starts from a 2-ply opening, so its 4-stone position is the opening plus
the first two moves of the game.

Usage: heldout_openings.py OUT.json [--n 300] [--seed 20261201]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2bench import N, canonical  # noqa: E402


def recorded_four_stone_positions(root="results_p2"):
    seen = set()
    files = []
    # *.jsonl.txt: failed attempts kept as evidence (also design-time games)
    for f in sorted(
        glob.glob(f"{root}/*/*.jsonl") + glob.glob(f"{root}/*/*.jsonl.txt")
    ):
        k = 0
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                oid = r.get("opening_id", "")
                if not oid.startswith("O2_") or len(r.get("moves") or []) < 2:
                    continue
                a, b = (int(t) for t in oid.split("_")[1:3])
                m1, m2 = int(r["moves"][0]["best"]), int(r["moves"][1]["best"])
                seen.add(canonical([a, m1], [b, m2]))
                k += 1
        if k:
            files.append({"file": f, "games": k})
    return seen, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()
    seen, files = recorded_four_stone_positions()
    rng = random.Random(args.seed)
    cells = list(range(N * N))
    chosen = {}
    while len(chosen) < args.n:
        b = rng.sample(cells, 2)
        w = rng.sample([c for c in cells if c not in b], 2)
        key = canonical(b, w)
        if key in seen or key in chosen:
            continue
        (b0, b1), (w0, w1) = key
        h = hashlib.sha256(
            json.dumps([list(key[0]), list(key[1])]).encode()
        ).hexdigest()
        chosen[key] = {
            "opening_id": f"O4_{b0:02d}_{w0:02d}_{b1:02d}_{w1:02d}",
            "moves": [b0, w0, b1, w1],
            "sha": h[:16],
            "split": "heldout",
        }
    out = {
        "schema": "quartz.p2.heldout_openings.v1",
        "seed": args.seed,
        "n": args.n,
        "excluded_positions": len(seen),
        "sources": files,
        "openings": [chosen[k] for k in sorted(chosen)],
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps(
            {
                "n": args.n,
                "excluded_positions": len(seen),
                "source_games": sum(s["games"] for s in files),
            }
        )
    )


if __name__ == "__main__":
    main()
