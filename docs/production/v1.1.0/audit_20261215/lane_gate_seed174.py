#!/usr/bin/env python3
"""How often the per-lane G6 failure test of Origin174 C08 flips with the bootstrap seed (2026-12-15 audit).

tools/quartz174/arena.py seeds each lane's bootstrap with boot_seed + abs(hash(lane)) % 100000; Python salts str
hashes per process unless PYTHONHASHSEED is fixed, so the seed changes from run to run. For the lanes whose
upper 95% bound sits near 0.50, re-run the same 10,000-resample pair bootstrap with 300 seeds and count failures
(capped midpoint < 0.40 or upper95 < 0.50, as in the frozen gate). Reads only; writes one JSON next to this script.
"""

import collections
import json
from pathlib import Path

import numpy as np

RAW = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run/c08_arena_a3/arena_pairs174.jsonl"
)
rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
MID = {"win": 1.0, "draw": 0.5, "loss": 0.0, "cap": 0.5}
pairs = collections.defaultdict(list)
for r in rows:
    pairs[(r["suite"], r["lane"], r["pair"])].append(MID[r["outcome_category"]])
lanes = collections.defaultdict(list)
for (s, l, p), v in pairs.items():
    lanes[(s, l)].append(float(np.mean(v)))
out = {}
for (s, l), xs in sorted(lanes.items()):
    x = np.array(xs)
    mid = float(x.mean())
    ups = []
    for seed in range(300):
        rng = np.random.default_rng(17408 + seed * 7919)
        idx = rng.integers(0, len(x), size=(10_000, len(x)))
        ups.append(float(np.quantile(x[idx].mean(axis=1), 0.975)))
    ups = np.array(ups)
    fails = float(np.mean((mid < 0.40) | (ups < 0.50)))
    if fails > 0 or abs(np.median(ups) - 0.5) < 0.03:
        out[f"{s}/{l}"] = {
            "pairs": len(x),
            "mid": mid,
            "upper95_median": float(np.median(ups)),
            "upper95_range": [float(ups.min()), float(ups.max())],
            "fail_fraction_over_seeds": fails,
        }
Path(__file__).with_name("lane_gate_seed174.json").write_text(
    json.dumps(out, indent=1) + "\n"
)
for k, v in out.items():
    print(k, json.dumps(v))
