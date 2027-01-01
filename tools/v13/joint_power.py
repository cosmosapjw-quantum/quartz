"""Paired block bootstrap for ARENA §3. No release decisions."""

import math
import numpy as np

STRATA = tuple(
    f"{m}_{kind}" for m in ("Combo171", "Gen2-174") for kind in ("low", "shared")
)
LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)


def chess_bound(pilot, t=0.12):
    """Necessary one-lane bound under historical iid resampling and d|n~Bin(n,.02)."""
    v = pilot["strata"]["Gen2-174_low"]["lane_summary"]["chess"]
    b, m, cap = pilot["B_per_stratum_recommended"], v["M_cap"], v["max_n"]
    mu = v["mean_n"]
    k = pilot["confirmation_k"]
    threshold = m * b * math.expm1(math.log(20 * k * (k + 1)) / b) / 0.95
    a = 0.05 * t + math.log1p(0.02 * math.expm1(-t))
    log_bound = -t * threshold + b * math.log1p(mu / cap * math.expm1(a * cap))
    return {
        "necessary_sum": threshold,
        "expected_sum": b * mu * 0.03,
        "power_upper": math.exp(min(0.0, log_bound)),
        "k": k,
        "B": b,
    }


def _pilot(row, limits):
    s = np.array(row["round_scores"], dtype=float)
    n = np.stack([row["lane_n"][l] for l in LANES], axis=1)
    d = np.stack([row["lane_d"][l] for l in LANES], axis=1)
    if (
        s.ndim != 1
        or len(s) < 16
        or not np.isfinite(s).all()
        or (s < 0).any()
        or (s > 1).any()
        or not 0 < s.mean() < 1
        or n.shape != (len(s), 9)
        or d.shape != n.shape
        or any(v.dtype.kind not in "iu" for v in (n, d))
        or (n <= 0).any()
        or (n > limits).any()
        or (d < 0).any()
        or (d > n).any()
        or row["errors"] != 0
        or row["gt100ms_rc"] != 0
    ):
        raise ValueError("invalid pilot, exceedance or non-identifiable alternative")
    # Map the empirical mean to 1/2 without clipping or breaking the pairing.
    s = 0.5 + (s - s.mean()) / (2 * max(s.mean(), 1 - s.mean()))
    return s, n, d


def trial_score(s, n, d, limits, threshold):
    """Complete event for a batch of sampled trials in one stratum."""
    score = np.log(0.25 + 0.75 * s / 0.48).sum(axis=1) > threshold
    tail = np.log1p(0.95 * (0.05 * n - d) / limits).sum(axis=1)
    return score & ((tail >= threshold) & (20 * d.sum(axis=1) <= n.sum(axis=1))).all(
        axis=1
    )


def simulate(strata, caps, *, k, b, replications, seed, hazard, block=1):
    """Independent strata. Empirical pairs, conditional 2%, and burst sensitivity
    (.04 or zero per time block) share indices. Fatal events include invalid
    load or timeout. One-round e factors. Hazard requires external support.
    """
    if (
        set(strata) != set(STRATA)
        or set(caps) != set(LANES)
        or any(type(x) is not int or x < 1 for x in (k, b, replications, block))
        or b % block
        or not 0 < hazard < 1
    ):
        raise ValueError("incomplete design or unregistered hazard")
    limits = np.array([caps[l] for l in LANES])
    if limits.dtype.kind not in "iu" or min(limits) < 1:
        raise ValueError("invalid caps")
    rows = [_pilot(strata[key], limits) for key in STRATA]
    if block > min(len(x[0]) for x in rows):
        raise ValueError("short pilot")
    rng = np.random.default_rng(seed)
    threshold = math.log(20 * k * (k + 1))
    hits = np.zeros(3, dtype=np.int64)
    done = 0
    while done < replications:
        r = min(32, replications - done)
        alive = np.ones((3, r), dtype=bool)
        calls = np.zeros(r, dtype=np.int64)
        for score, counts, misses in rows:
            starts = rng.integers(len(score), size=(r, b // block))
            ix = ((starts[:, :, None] + np.arange(block)) % len(score)).reshape(r, b)
            s, n, d = score[ix], counts[ix], misses[ix]
            calls += n.sum(axis=(1, 2))
            bursts = (
                0.04
                * rng.integers(2, size=starts.shape).repeat(block, axis=1)[:, :, None]
            )
            for j, draw in enumerate(
                (d, rng.binomial(n, 0.02), rng.binomial(n, bursts))
            ):
                alive[j] &= trial_score(s, n, draw, limits, threshold)
        alive &= rng.random(r) < np.exp(calls * math.log1p(-hazard))
        hits += alive.sum(axis=1)
        done += r
    out = {}
    for name, x in zip(("empirical", "p02", "burst02"), hits):
        out[name] = {"joint_hits": int(x), "fraction": float(x) / done}
    return {
        "k": k,
        "B": b,
        "n_sim": done,
        "seed": seed,
        "hazard": hazard,
        "sensitivity_block": block,
        "scenarios": out,
    }


def validate_design(design, k, rounds=32):
    grid = design["blocks_per_stratum"]
    rates, lengths = design["fatal_per_request"], design["resample_lengths"]
    hours = design["available_hours"]
    if (
        type(k) is not int
        or k < 12
        or type(design["k"]) is not int
        or k != design["k"]
        or type(design["seed"]) is not int
        or design["seed"] < 0
        or type(hours) not in (float, int)
        or not math.isfinite(hours)
        or hours <= 0
        or type(design["replications"]) is not int
        or design["replications"] < 10000
        or not grid
        or grid != sorted(set(grid))
        or any(type(b) is not int or b < 192 for b in grid)
        or len(set(rates)) < 2
        or any(type(h) not in (float, int) or not 0 < h < 1 for h in rates)
        or 1 not in lengths
        or len(set(lengths)) < 2
        or any(
            type(x) is not int or not 1 <= x <= rounds or any(b % x for b in grid)
            for x in lengths
        )
        or not design["hazard_basis_sha256"]
        or type(design["inference_rounds_per_block"]) is not int
        or design["inference_rounds_per_block"] != 1
    ):
        raise ValueError("invalid prospective power design")
    return True


def size(strata, caps, k, design):
    import itertools

    validate_design(design, k)
    grid = design["blocks_per_stratum"]
    hazards, lengths = design["fatal_per_request"], design["resample_lengths"]
    reps = design["replications"]
    if (
        type(reps) is not int
        or reps < 10000
        or not grid
        or grid != sorted(set(grid))
        or min(grid) < 192
        or len(set(hazards)) < 2
        or 1 not in lengths
        or max(lengths) < 2
        or not design.get("hazard_basis_sha256")
        or design.get("inference_rounds_per_block") != 1
    ):
        raise ValueError(
            "register power grid, rare events and one-round identifiability"
        )
    # Hoeffding + union bound over all design cells, for Monte Carlo error only.
    penalty = math.sqrt(
        math.log(3 * len(grid) * len(hazards) * len(lengths) / 0.05) / (2 * reps)
    )
    table = {}
    for b in grid:
        runs = [
            simulate(
                strata,
                caps,
                k=k,
                b=b,
                replications=reps,
                seed=design["seed"] + i,
                hazard=h,
                block=d,
            )
            for i, (h, d) in enumerate(itertools.product(hazards, lengths))
        ]
        lower = (
            min(v["fraction"] for run in runs for v in run["scenarios"].values())
            - penalty
        )
        table[str(b)] = {"runs": runs, "simultaneous_mc_lower": max(0.0, lower)}
        if lower >= 0.8:
            return b, table
    return None, table
