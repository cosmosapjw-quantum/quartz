#!/usr/bin/env python3
"""Cost-strength frontier of several arms against one common reference arm.

Every input file must be ``X vs REF`` with the same REF (e.g. A1@64).  For
each X: NN evaluations per X move relative to REF on the same games, score
of X with the one-sided lower bound, Elo.  Then
  * equal-strength cost: the cheapest X whose score lower bound clears the
    non-inferiority bound (0.5 - margin), reported as its cost ratio;
  * dominance: X dominates Y if X is no more expensive and its score lower
    bound exceeds Y's upper bound.
Usage: frontier.py [--margin 0.05] FILE.jsonl ...
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2analyze import load, summarize  # noqa: E402


def elo(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / s - 1.0)


def main(argv):
    margin = 0.05
    if "--margin" in argv:
        margin = float(argv[argv.index("--margin") + 1])
    files = [a for a in argv if a.endswith(".jsonl")]
    pts = []
    refs = set()
    for f in files:
        rows = load([f])
        refs.add(rows[0]["y"])
        s = summarize(rows, margin=margin)
        pts.append(
            {
                "arm": rows[0]["x"],
                "games": s["games"],
                "ratio": s["ratio_ec"],
                "ratio_ub95": s["ratio_ec_ub95_one_sided"],
                "score": s["score_x"],
                "score_ci95": s["score_x_ci95"],
                "score_lb95": s["score_x_lb95_one_sided"],
                "elo": elo(s["score_x"]),
                "ec_x": s["X_ec_per_move"],
                "ec_ref": s["Y_ec_per_move"],
            }
        )
    assert len(refs) == 1, refs
    pts.sort(key=lambda p: p["ratio"])
    print(f"reference: {refs.pop()}  (non-inferiority bound {0.5 - margin:.2f})")
    print(
        "| arm | games | NN evals/move (ref) | ratio | ub95 | score [95% CI] | lb95 | Elo |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for p in pts:
        lo, hi = p["score_ci95"]
        print(
            f"| {p['arm']} | {p['games']} | {p['ec_x']:.1f} ({p['ec_ref']:.1f}) | {p['ratio']:.3f} | "
            f"{p['ratio_ub95']:.3f} | {p['score']:.3f} [{lo:.3f}, {hi:.3f}] | {p['score_lb95']:.3f} | "
            f"{p['elo']:+.0f} |"
        )
    ok = [p for p in pts if p["score_lb95"] > 0.5 - margin]
    if ok:
        best = min(ok, key=lambda p: p["ratio_ub95"])
        print(
            f"\nequal-strength cost: cheapest non-inferior arm {best['arm']} at ratio {best['ratio']:.3f} "
            f"(ub95 {best['ratio_ub95']:.3f})"
        )
    dom = []
    for a in pts:
        for b in pts:
            if a is b:
                continue
            if (
                a["ratio_ub95"] <= b["ratio"]
                and a["score_ci95"][0] > b["score_ci95"][1]
            ):
                dom.append(f"{a['arm']} dominates {b['arm']}")
    if dom:
        print(
            "dominance (cheaper or equal cost, score CI strictly above): "
            + "; ".join(dom)
        )
    json.dump(pts, sys.stderr, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
