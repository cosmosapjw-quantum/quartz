#!/usr/bin/env python3
"""Analysis for P2 benchmark JSONL produced by scripts/p2/p2bench.py.

Unit of independence: one opening (D4-canonical 2-ply position).  For every
(model, opening) the two colour-swapped games form one paired observation;
uncertainty is a cluster bootstrap over openings (all models and both colours
of an opening resampled together), so games that share an opening are never
treated as independent.

Reported per (X arm, Y arm) group:
  * score of X with 95% two-sided and one-sided (lower 5%) bootstrap bounds
    and the non-inferiority verdict against a pre-declared margin;
  * NN cost per move for both sides: logical ``evaluator_calls`` and physical
    forward rows, ratio-of-sums with bootstrap CI of the X/Y ratio;
  * wall / Rust CPU / Python CPU per move;
  * stop-reason histogram for X;
  * shadow diagnostics when X carries ``meta.shadow_certificate``.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def boot(clusters, stat, n=4000, seed=12345):
    rng = random.Random(seed)
    keys = list(clusters)
    vals = []
    for _ in range(n):
        sample = [clusters[keys[rng.randrange(len(keys))]] for _ in keys]
        vals.append(stat(sample))
    vals.sort()

    def q(a):
        return vals[min(len(vals) - 1, max(0, int(a * len(vals))))]

    return q(0.025), q(0.975), q(0.05)


def boot_quantile(clusters, stat, q, n=4000, seed=6789):
    rng = random.Random(seed)
    keys = list(clusters)
    vals = sorted(
        stat([clusters[keys[rng.randrange(len(keys))]] for _ in keys]) for _ in range(n)
    )
    return vals[min(len(vals) - 1, int(q * len(vals)))]


def summarize(rows, margin=0.05):
    by_open = collections.defaultdict(list)
    for r in rows:
        by_open[r["opening_id"]].append(r)
    clusters = {}
    for oid, rs in by_open.items():
        clusters[oid] = {
            "score": [r["x_score"] for r in rs],
            "X": [r["agg"]["X"] for r in rs],
            "Y": [r["agg"]["Y"] for r in rs],
        }

    def score(sample):
        s = [v for c in sample for v in c["score"]]
        return sum(s) / max(1, len(s))

    def per_move(side, key):
        def f(sample):
            num = sum(a[key] for c in sample for a in c[side])
            den = sum(a["moves"] for c in sample for a in c[side])
            return num / max(1, den)

        return f

    def ratio(key):
        def f(sample):
            x = per_move("X", key)(sample)
            y = per_move("Y", key)(sample)
            return x / y if y else float("nan")

        return f

    all_c = list(clusters.values())
    lo, hi, lb = boot(clusters, score)
    out = {
        "games": len(rows),
        "openings": len(clusters),
        "models": sorted({r["model"] for r in rows}),
        "x_manifest": sorted({r["x_manifest"] for r in rows}),
        "y_manifest": sorted({r["y_manifest"] for r in rows}),
        "score_x": score(all_c),
        "score_x_ci95": (lo, hi),
        "score_x_lb95_one_sided": lb,
        "ni_margin": margin,
        "noninferior_vs_y": lb > 0.5 - margin,
    }
    for key in ("ec", "rows", "wall_ms", "srv_cpu_ms", "py_cpu_ms"):
        out[f"X_{key}_per_move"] = per_move("X", key)(all_c)
        out[f"Y_{key}_per_move"] = per_move("Y", key)(all_c)
    for key in ("ec", "rows", "wall_ms"):
        out[f"ratio_{key}"] = ratio(key)(all_c)
        rlo, rhi, _ = boot(clusters, ratio(key), n=2000)
        out[f"ratio_{key}_ci95"] = (rlo, rhi)
    # One-sided 95% upper bound of the NN-evaluation ratio (95th percentile),
    # the pre-registered P2 cost endpoint.
    out["ratio_ec_ub95_one_sided"] = boot_quantile(clusters, ratio("ec"), 0.95, n=4000)
    wld = collections.Counter()
    for r in rows:
        wld[
            "win" if r["x_score"] == 1 else "loss" if r["x_score"] == 0 else "draw"
        ] += 1
    out["x_wld"] = dict(wld)
    stops = collections.Counter()
    for r in rows:
        for m in r["moves"]:
            if m["side"] == "X":
                st = str(m.get("stop") or "")
                stops[st.split(" ")[0].split("{")[0]] += 1
    out["x_stop_reasons"] = dict(stops.most_common())
    sh = collections.Counter()
    lock_saved = 0
    lock_den = 0
    for r in rows:
        for m in r["moves"]:
            meta = m.get("meta") if m["side"] == "X" else None
            if not meta:
                continue
            cert = meta.get("shadow_certificate")
            if cert:
                kind = cert["kind"]
                sh[f"cert_{kind}"] += 1
                sh[f"cert_{kind}_agree"] += int(cert["move"] == m["best"])
                sh[f"cert_{kind}_ec"] += int(m.get("ec") or 0)
                sh[f"cert_{kind}_search_safe"] += int(
                    bool(cert.get("search_best_safe"))
                )
                sh[f"cert_{kind}_search_forced_win"] += int(
                    bool(cert.get("search_best_forced_win"))
                )
            fl = meta.get("first_exact_lock")
            it = int(m.get("it") or 0)
            if fl is not None and it:
                lock_saved += max(0, it - int(fl))
            lock_den += it
            sh["searched_moves"] += 1
            sh["searched_ec"] += int(m.get("ec") or 0)
    if sh:
        out["shadow"] = dict(sh)
        out["shadow_exact_lock_visit_saving_frac"] = lock_saved / max(1, lock_den)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--by-model", action="store_true")
    args = ap.parse_args()
    rows = load(args.files)
    groups = collections.defaultdict(list)
    for r in rows:
        key = (r["x"], r["y"]) + ((r["model"],) if args.by_model else ())
        groups[key].append(r)
    res = {" vs ".join(k): summarize(v, args.margin) for k, v in sorted(groups.items())}
    json.dump(res, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main()
