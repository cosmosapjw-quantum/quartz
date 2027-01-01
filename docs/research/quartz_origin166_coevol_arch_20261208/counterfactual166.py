#!/usr/bin/env python3
"""Origin166 C03 (Experiment A): Teacher-Free Paired Counterfactual Dataset Across All 7 Game Families.

Runs `mcts_demo166 --coevol166 counterfactual` in parallel across all 9 COEVOL9_166 lanes
spanning all 7 families (tictactoe, othello6, othello8, gravity_connect4, hex5, chess,
gomoku7, gomoku15_omok, go9_cn) with uniform randomized computation propensity p(q|H_t) = 1/3,
strict disjoint train/cal/test root splits, and Pons exact WDL enrichment on gravity_connect4.

Measures:
  1. Ideal Gaussian VOI from root Welford statistics,
  2. Empirical MCTS relative-update surrogate max(d_rel - gap, 0),
  3. Realized terminal decision gain G(q|H) = U_{a_q} - U_{a_0},
  4. Empirical negative-G false-positive surrogate incidence (P3).
"""

import concurrent.futures
import gzip
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
BIN = RUN / "native166" / "mcts_demo166"
OUT = RUN / "exp_a_counterfactual166"
OUT.mkdir(parents=True, exist_ok=True)

COEVOL9 = (
    ("tictactoe", "tictactoe", 120),
    ("othello6", "othello", 120),
    ("othello8", "othello", 80),
    ("gravity_connect4", "connect4", 120),
    ("hex5", "hex", 120),
    ("chess", "chess", 70),
    ("gomoku7", "gomoku", 100),
    ("gomoku15_omok", "gomoku", 70),
    ("go9_cn", "go", 80),
)


def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def gauss_voi(m, sig, g):
    if sig <= 1e-6:
        return max(m - g, 0.0)
    z = (m - g) / sig
    return max(0.0, sig * norm_pdf(z) + (m - g) * norm_cdf(z))


def run_lane(item):
    lane, fam, n_roots = item
    seed = 1660300 + sum(ord(c) for c in lane)
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(BIN), "--coevol166", "counterfactual", lane, str(n_roots), str(seed)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    wall = time.perf_counter() - t0
    rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
    out_gz = OUT / f"{lane}_cf.jsonl.gz"
    with gzip.open(out_gz, "wt") as f:
        for r in rows:
            r["family"] = fam
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    # Per-lane stats
    gains, surrs, vois, flips = [], [], [], []
    neg_fp = 0
    pos_surr = 0
    for r in rows:
        for st in r["steps"]:
            g = float(st["realized_gain"])
            surr = float(st["surrogate_gain"])
            x = st["x"]
            s1, s2, cov = float(x[5]), float(x[6]), float(x[7])
            sig_d = math.sqrt(max(s1 * s1 + s2 * s2 - 2.0 * cov, 1e-4)) * 0.5
            voi = gauss_voi(0.0, sig_d, float(st["gap_12"]))
            gains.append(g)
            surrs.append(surr)
            vois.append(voi)
            flips.append(1.0 if st["flipped"] else 0.0)
            if surr > 0.01:
                pos_surr += 1
                if g < -1e-6:
                    neg_fp += 1
    gains_a = np.asarray(gains, dtype=np.float64)
    surrs_a = np.asarray(surrs, dtype=np.float64)
    vois_a = np.asarray(vois, dtype=np.float64)
    corr_surr_g = (
        float(np.corrcoef(surrs_a, gains_a)[0, 1])
        if np.std(surrs_a) > 1e-9 and np.std(gains_a) > 1e-9
        else 0.0
    )
    corr_voi_g = (
        float(np.corrcoef(vois_a, gains_a)[0, 1])
        if np.std(vois_a) > 1e-9 and np.std(gains_a) > 1e-9
        else 0.0
    )
    return lane, dict(
        family=fam,
        roots=len(rows),
        forks=len(gains),
        flip_rate=float(np.mean(flips)),
        mean_realized_gain=float(np.mean(gains_a)),
        std_realized_gain=float(np.std(gains_a)),
        mean_surrogate_gain=float(np.mean(surrs_a)),
        mean_gaussian_voi=float(np.mean(vois_a)),
        corr_surrogate_vs_gain=corr_surr_g,
        corr_voi_vs_gain=corr_voi_g,
        positive_surrogate_count=pos_surr,
        negative_gain_given_pos_surr_count=neg_fp,
        negative_gain_given_pos_surr_rate=float(neg_fp / max(pos_surr, 1)),
        wall_s=wall,
    )


def main():
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0 = time.process_time() + ru0.ru_utime + ru0.ru_stime
    w0 = time.perf_counter()
    per_lane = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for lane, info in ex.map(run_lane, COEVOL9):
            per_lane[lane] = info
            print(
                f"CF {lane:17s} | forks={info['forks']:4d} flip={info['flip_rate']:.3f} "
                f"std_G={info['std_realized_gain']:.4f} negG|posSurr={info['negative_gain_given_pos_surr_rate']:.3f}",
                flush=True,
            )
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (time.process_time() + ru1.ru_utime + ru1.ru_stime) - c0
    wall_s = time.perf_counter() - w0

    total_forks = sum(v["forks"] for v in per_lane.values())
    total_pos_surr = sum(v["positive_surrogate_count"] for v in per_lane.values())
    total_neg_fp = sum(
        v["negative_gain_given_pos_surr_count"] for v in per_lane.values()
    )
    neg_fp_rate = float(total_neg_fp / max(total_pos_surr, 1))
    # Family macro averages
    fams = sorted({v["family"] for v in per_lane.values()})
    fam_std = {
        f: float(
            np.mean(
                [v["std_realized_gain"] for v in per_lane.values() if v["family"] == f]
            )
        )
        for f in fams
    }
    macro_std_g = float(np.mean(list(fam_std.values())))

    summary = dict(
        schema="origin166_exp_a_counterfactual/v1",
        lanes=len(per_lane),
        families=fams,
        total_roots=sum(v["roots"] for v in per_lane.values()),
        total_forks=total_forks,
        macro_std_realized_gain=macro_std_g,
        total_positive_surrogate=total_pos_surr,
        total_negative_gain_given_pos_surr=total_neg_fp,
        negative_gain_given_pos_surr_rate=neg_fp_rate,
        per_lane=per_lane,
        science_cpu_seconds=cpu_s,
        wall_seconds=wall_s,
        p3_held=bool(total_forks >= 2700 and macro_std_g > 0.01 and neg_fp_rate > 0.05),
    )
    (OUT / "COUNTERFACTUAL166.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXP_A_SUMMARY",
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "total_forks",
                    "macro_std_realized_gain",
                    "negative_gain_given_pos_surr_rate",
                    "p3_held",
                    "science_cpu_seconds",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
