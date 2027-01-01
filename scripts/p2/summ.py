#!/usr/bin/env python3
"""One-line summaries of p2bench JSONL files (wraps p2analyze.summarize)."""

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2analyze import load, summarize  # noqa: E402

by_model = "--by-model" in sys.argv
for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
    rows = load([f])
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["x"], r["y"]) + ((r["model"],) if by_model else ())].append(r)
    for k, rs in sorted(groups.items()):
        r = summarize(rs)
        lo, hi = r["score_x_ci95"]
        rlo, rhi = r["ratio_ec_ci95"]
        stops = dict(list(r["x_stop_reasons"].items())[:6])
        print(
            f"{' vs '.join(k):34s} n={r['games']:4d} S={r['score_x']:.3f} [{lo:.3f},{hi:.3f}] "
            f"lb={r['score_x_lb95_one_sided']:.3f} ec={r['X_ec_per_move']:.1f}/{r['Y_ec_per_move']:.1f} "
            f"ratio={r['ratio_ec']:.3f} [{rlo:.3f},{rhi:.3f}] ub1={r['ratio_ec_ub95_one_sided']:.3f} cpu={r['X_srv_cpu_ms_per_move']:.1f}/"
            f"{r['Y_srv_cpu_ms_per_move']:.1f} wall={r['X_wall_ms_per_move']:.0f}/{r['Y_wall_ms_per_move']:.0f} "
            f"stops={stops}"
        )
