#!/usr/bin/env python3
"""Markdown tables + JSON for p2bench JSONL files (wraps p2analyze.summarize).

Per comparison file: score of X with cluster-bootstrap CI and one-sided lower
bound, Elo difference implied by the score, NN evaluations per move and their
X/Y ratio with CI and one-sided upper bound, physical rows per forward call
(batching), CPU per move (Rust server + Python incl. NN), wall per move,
per-game NN totals for X, Y and both, censoring (server restarts) and illegal
moves.  ``--by-model`` adds one row per checkpoint.

Usage: p2report.py [--by-model] [--json OUT.json] FILE.jsonl ...
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2analyze import load, summarize  # noqa: E402


def elo(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / s - 1.0)


def extras(rows):
    tot = {s: collections.Counter() for s in "XY"}
    nb = collections.Counter()
    restarts = collections.Counter()
    illegal = collections.Counter()
    for r in rows:
        for s in "XY":
            for k, v in r["agg"][s].items():
                tot[s][k] += v or 0
        for m in r["moves"]:
            nb[m["side"]] += int(m.get("nb") or 0)
            restarts[m["side"]] += int(bool(m.get("server_restart")))
            illegal[m["side"]] += int(bool(m.get("illegal")))
    n = max(1, len(rows))
    out = {}
    for s in "XY":
        mv = max(1, tot[s]["moves"])
        out[f"{s}_cpu_ms_per_move"] = (tot[s]["srv_cpu_ms"] + tot[s]["py_cpu_ms"]) / mv
        out[f"{s}_rows_per_forward"] = tot[s]["rows"] / max(1, nb[s])
        out[f"{s}_ec_per_game"] = tot[s]["ec"] / n
        out[f"{s}_moves_per_game"] = tot[s]["moves"] / n
        out[f"{s}_server_restarts"] = restarts[s]
        out[f"{s}_illegal_moves"] = illegal[s]
    out["ec_per_game_both"] = out["X_ec_per_game"] + out["Y_ec_per_game"]
    out["cpu_ratio"] = out["X_cpu_ms_per_move"] / max(1e-9, out["Y_cpu_ms_per_move"])
    return out


def row_md(name, r):
    lo, hi = r["score_x_ci95"]
    rlo, rhi = r["ratio_ec_ci95"]
    return (f"| {name} | {r['games']} | {r['score_x']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{r['score_x_lb95_one_sided']:.3f} | {elo(r['score_x']):+.0f} [{elo(lo):+.0f}, {elo(hi):+.0f}] | "
            f"{r['X_ec_per_move']:.1f} / {r['Y_ec_per_move']:.1f} | {r['ratio_ec']:.3f} [{rlo:.3f}, {rhi:.3f}] | "
            f"{r['ratio_ec_ub95_one_sided']:.3f} | {r['X_cpu_ms_per_move']:.0f} / {r['Y_cpu_ms_per_move']:.0f} | "
            f"{r['X_ec_per_game']:.0f} / {r['Y_ec_per_game']:.0f} | "
            f"{r['X_server_restarts'] + r['Y_server_restarts']} |")


HEADER = ("| X vs Y | games | score X [95% CI] | lb95 (1-sided) | Elo X-Y [95% CI] | NN evals/move X / Y | "
          "ratio X/Y [95% CI] | ub95 (1-sided) | CPU ms/move X / Y | NN evals/game X / Y | restarts |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|")


def main(argv):
    by_model = "--by-model" in argv
    jpath = None
    if "--json" in argv:
        jpath = argv[argv.index("--json") + 1]
    files = [a for a in argv if a.endswith(".jsonl")]
    res = {}
    print(HEADER)
    for f in files:
        rows = load([f])
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r["x"], r["y"]) + ((r["model"],) if by_model else ())].append(r)
        for k, rs in sorted(groups.items()):
            r = summarize(rs)
            r.update(extras(rs))
            name = f"{k[0]} vs {k[1]}" + (f" (model {k[2]})" if by_model else "")
            res[name + f" [{Path(f).parent.name}]"] = r
            print(row_md(name, r))
    if jpath:
        with open(jpath, "w") as fh:
            json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1:])
