#!/usr/bin/env python3
"""R02 check of finding F-R02-1: recompute the Origin174 MathHarness operator weights exactly as
tools/quartz174/mutate.py does, compare with the published candidate.json, and show that the latency field
the rows actually carry ('us') never enters the score. Also reports the weights with the latency term fed
from 'us' (cost = us / 400, the 400 us line of the failure taxonomy) and with teacher_transfer excluded,
as reference values only; the weights used from C05 on are decided there."""
import collections
import json
import math
import subprocess as sp
from pathlib import Path

S = Path.home() / "quantum/research/quartz_v12_convergence_20261215"
PLAN = "bfefd9b18ab38f29e7b63efd72fa74670fe7dd95"
D = "docs/research"


def show(path):
    return sp.run(["git", "show", f"{PLAN}:{path}"], cwd=S, capture_output=True, text=True, check=True).stdout


rows = [json.loads(l) for l in show(f"{D}/quartz_origin173_prod_release_20261214/descendants173.jsonl").splitlines() if l.strip()]
published = json.loads(show(f"{D}/quartz_origin174/candidate.json"))["mathharness_weights"]["clone_normalized_weights"]


def weights(records, cost_fn, exclude=()):
    sig = collections.Counter(r["signature"] for r in records)
    raw = collections.defaultdict(float)
    for r in records:
        if r["operator"] in exclude:
            continue
        g = float(r.get("sel_gain", r.get("gain", 0.0)))
        c = cost_fn(r)
        u = g - 0.15 * max(0.0, c - 1.0) - 0.50 * max(0.0, -g)
        raw[str(r["operator"])] += math.exp(max(-4.0, min(4.0, 2.0 * u))) / sig[r["signature"]]
    t = sum(raw.values())
    return {k: v / t for k, v in sorted(raw.items())}


as_coded = weights(rows, lambda r: float(r.get("sel_cost", r.get("cost", 1.0))))
with_latency = weights(rows, lambda r: float(r["us"]) / 400.0)
with_latency_no_teacher = weights(rows, lambda r: float(r["us"]) / 400.0, exclude=("teacher_transfer",))
cost_keys = collections.Counter(k for r in rows for k in r if k in ("sel_cost", "cost", "us"))
out = {
    "rows": len(rows), "cost_keys_present": dict(cost_keys),
    "as_coded_equals_published": all(abs(as_coded[k] - published[k]) < 1e-12 for k in published) and set(as_coded) == set(published),
    "max_abs_diff_as_coded_vs_published": max(abs(as_coded[k] - published[k]) for k in published),
    "latency_term_always_zero_as_coded": all(float(r.get("sel_cost", r.get("cost", 1.0))) == 1.0 for r in rows),
    "weights_published": published,
    "reference_weights_latency_from_us_over_400": with_latency,
    "reference_weights_latency_and_no_teacher_transfer": with_latency_no_teacher,
    "teacher_transfer_mass_published": published.get("teacher_transfer"),
    "us_quantiles_by_operator": {op: sorted(float(r["us"]) for r in rows if r["operator"] == op)[len([1 for r in rows if r["operator"] == op]) // 2]
                                 for op in sorted({r["operator"] for r in rows})},
}
print(json.dumps(out, indent=1))
