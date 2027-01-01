#!/usr/bin/env python3
"""Origin163 R06 calibration-only selection boundary & Monte Carlo SE pilot (B=2,000 vs B=20,000).

Reads ONLY calibration arrays from RUN162/learning162/frontier162 (no test-root selection).
Writes RUN/probe163/R06_SELECTION_PILOT163.json.
"""

import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np

import engine163 as E

ALPHA = 0.05
DELTA = 0.010
THRESHOLDS = (ALPHA / 4, ALPHA / 3, ALPHA / 2, ALPHA)
SEEDS = (1595101, 1595103, 1595107)
ARMS = ("L", "LW", "KS", "KSW")


class Frontier(dict):
    def __init__(self, a):
        super().__init__({k: a[k] for k in a.files})
        for split in ("cal", "test"):
            ov = self[f"{split}__overridden"]
            self[f"{split}__regret_visitlast"] = self[f"{split}__regret_last"]
            self[f"{split}__chosen_visitlast"] = self[f"{split}__chosen_last"]
            self[f"{split}__regret_last"] = np.where(
                ov, self[f"{split}__regret_prior"], self[f"{split}__regret_last"]
            )
            self[f"{split}__chosen_last"] = np.where(
                ov, self[f"{split}__chosen_prior"], self[f"{split}__chosen_last"]
            )


def cluster_boot_p(diff_2xR, games, B_val, tag):
    """Fast vectorized cluster bootstrap p-values for N=32 and N=128 without allocating (B, R, R)."""
    ids, cl = np.unique(np.asarray(games), return_inverse=True)
    n_cl = len(ids)
    cl_counts = np.bincount(cl, minlength=n_cl).astype(np.float64)
    cl_sums = np.zeros((2, n_cl), dtype=np.float64)
    for j in range(2):
        cl_sums[j] = np.bincount(cl, weights=diff_2xR[j], minlength=n_cl)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    )
    draws = rng.integers(0, n_cl, size=(B_val, n_cl))
    w = np.zeros((B_val, n_cl), dtype=np.float64)
    for b in range(B_val):
        w[b] = np.bincount(draws[b], minlength=n_cl)
    denom = w @ cl_counts
    means = (w @ cl_sums.T) / denom[:, None]
    ps = (1.0 + (means >= DELTA).sum(0)) / (B_val + 1.0)
    return float(ps.max())


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    near_boundary = []
    per_lane = {}
    for lane in E.lanes():
        meta = E.read(E.RUN162 / "learning162" / "frontier162" / f"{lane}.json")
        a = Frontier(np.load(E.RUN162 / "learning162" / "frontier162" / f"{lane}.npz"))
        names = meta["models"]
        cal_g = meta["calibration_games"]
        lane_rec = {}
        for rule in ("last", "hybrid"):
            r32 = a[f"cal__regret_{rule}"][
                [names.index(f"L_w32_s{s}") for s in SEEDS]
            ].mean(0)
            rule_rec = {}
            for arm in ARMS:
                pv = {}
                for h in (16, 8, 4, 2):
                    rh = a[f"cal__regret_{rule}"][
                        [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
                    ].mean(0)
                    p20k = cluster_boot_p(
                        rh - r32,
                        cal_g,
                        20000,
                        f"origin163:r06cal:{rule}:{arm}:{h}:{lane}",
                    )
                    se2k = math.sqrt(p20k * (1.0 - p20k) / 2000.0)
                    se20k = math.sqrt(p20k * (1.0 - p20k) / 20000.0)
                    min_dist = min(abs(p20k - th) for th in THRESHOLDS)
                    pv[str(h)] = dict(
                        p20k=p20k, se2k=se2k, se20k=se20k, min_holm_dist=min_dist
                    )
                    if min_dist <= 3.0 * se2k:
                        near_boundary.append(
                            dict(
                                lane=lane,
                                rule=rule,
                                arm=arm,
                                width=h,
                                p20k=p20k,
                                min_holm_dist=min_dist,
                                se2k=se2k,
                                se20k=se20k,
                            )
                        )
                rule_rec[arm] = pv
            lane_rec[rule] = rule_rec
        per_lane[lane] = lane_rec
    out = dict(
        schema="origin163_r06_selection_pilot/v1",
        delta=DELTA,
        alpha=ALPHA,
        se_at_0_0125=dict(
            B2000=math.sqrt(0.0125 * 0.9875 / 2000),
            B20000=math.sqrt(0.0125 * 0.9875 / 20000),
        ),
        cells_within_3se2k_of_holm=len(near_boundary),
        cells_within_3se20k_of_holm=sum(
            c["min_holm_dist"] <= 3.0 * c["se20k"] for c in near_boundary
        ),
        near_boundary=sorted(near_boundary, key=lambda c: c["min_holm_dist"])[:25],
        per_lane=per_lane,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe163" / "R06_SELECTION_PILOT163.json", out)
    print(
        "R06_PILOT163",
        "near_3se2k=",
        out["cells_within_3se2k_of_holm"],
        "near_3se20k=",
        out["cells_within_3se20k_of_holm"],
        "wall=",
        round(out["wall_s"], 1),
    )


if __name__ == "__main__":
    main()
