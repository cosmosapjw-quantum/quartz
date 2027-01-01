#!/usr/bin/env python3
"""Reproduce Origin153 finite theory checks using the Python standard library.

These checks concern specification arithmetic. They do not validate native Quartz,
establish population uncertainty bounds, or replace the proofs in the theory note.
The default run evaluates 750,000 exact rent-or-buy cases and two seeded 10,000-case
checks. It preserves the older mcts_theory_checks153.json file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
from fractions import Fraction
from pathlib import Path


def rent_or_buy_grid() -> dict:
    """Check the discrete threshold policy with exact integer arithmetic."""
    cases = 0
    max_ratio = Fraction(0, 1)
    witness = None
    for acquisition_cost in range(1, 101):
        for fresh_extra_cost in range(1, 51):
            threshold = (acquisition_cost + fresh_extra_cost - 1) // fresh_extra_cost
            for requests in range(1, 151):
                online = (
                    requests * fresh_extra_cost
                    if requests < threshold
                    else (threshold - 1) * fresh_extra_cost + acquisition_cost
                )
                optimum = min(requests * fresh_extra_cost, acquisition_cost)
                # All quantities are positive integers; this comparison is exact.
                assert online < 2 * optimum, (
                    acquisition_cost,
                    fresh_extra_cost,
                    requests,
                    online,
                    optimum,
                )
                ratio = Fraction(online, optimum)
                if ratio > max_ratio:
                    max_ratio = ratio
                    witness = {
                        "acquisition_cost": acquisition_cost,
                        "fresh_extra_cost": fresh_extra_cost,
                        "requests": requests,
                        "purchase_at_request": threshold,
                        "online_cost": online,
                        "offline_cost": optimum,
                    }
                cases += 1
    assert cases == 750_000
    assert max_ratio == Fraction(199, 100)
    return {
        "cases": cases,
        "ranges_inclusive": {
            "acquisition_cost": [1, 100],
            "fresh_extra_cost": [1, 50],
            "requests": [1, 150],
        },
        "all_cost_comparisons_exact_integers": True,
        "max_ratio_exact": str(max_ratio),
        "max_ratio": float(max_ratio),
        "max_ratio_witness": witness,
        "status": "PASS_FINITE_GRID",
        "claim_scope": "Finite grid check; the general bound requires the stated proof assumptions.",
    }


def kl_robust_bound(rng: random.Random) -> dict:
    """Check the derived KL lower bound with bounded utility perturbations."""
    min_slack = math.inf
    max_normalization_error = 0.0
    cases = 10_000
    tolerance = 1e-12
    for case in range(cases):
        raw_prior = [rng.random() + 0.01 for _ in range(7)]
        prior_sum = sum(raw_prior)
        prior = [value / prior_sum for value in raw_prior]
        estimated_gain = [rng.uniform(-1.0, 1.0) for _ in range(7)]
        temperature = rng.uniform(0.1, 2.0)
        delta = rng.uniform(0.0, 0.1)
        true_gain = [value + rng.uniform(-delta, delta) for value in estimated_gain]
        unnormalized = [
            probability * math.exp(value / temperature)
            for probability, value in zip(prior, estimated_gain)
        ]
        normalizer = sum(unnormalized)
        posterior = [value / normalizer for value in unnormalized]
        divergence = sum(
            after * math.log(after / before) for after, before in zip(posterior, prior)
        )
        actual_gain_change = sum(
            (after - before) * value
            for after, before, value in zip(posterior, prior, true_gain)
        )
        l1_shift = sum(abs(after - before) for after, before in zip(posterior, prior))
        lower_bound = temperature * divergence - delta * l1_shift
        slack = actual_gain_change - lower_bound
        assert math.isfinite(slack)
        assert slack >= -tolerance, (case, slack, actual_gain_change, lower_bound)
        assert all(
            abs(actual - estimated) <= delta + tolerance
            for actual, estimated in zip(true_gain, estimated_gain)
        )
        min_slack = min(min_slack, slack)
        max_normalization_error = max(
            max_normalization_error, abs(sum(posterior) - 1.0)
        )
    return {
        "cases": cases,
        "candidates_per_case": 7,
        "minimum_slack": min_slack,
        "maximum_probability_normalization_error": max_normalization_error,
        "comparison_tolerance": tolerance,
        "status": "PASS_SEEDED_FINITE_CHECK",
        "claim_scope": "Floating-point checks of the stated algebraic bound; no calibrated empirical uncertainty is asserted.",
    }


def coarse_bucket(history: tuple[int, ...]) -> int:
    """A deterministic deliberately poor hash, independent of PYTHONHASHSEED."""
    value = 0
    for action in history:
        value = (value * 31 + action + 1) % 13
    return value


def exact_index_with_collisions(rng: random.Random) -> dict:
    """An exact multimap must agree with a full scan despite adversarial collisions."""
    records: list[tuple[tuple[int, ...], int]] = []
    index: dict[tuple[int, int], list[int]] = {}
    for _ in range(2_000):
        history = tuple(rng.randrange(9) for _ in range(rng.randrange(1, 8)))
        epoch = rng.randrange(3)
        record_id = len(records)
        records.append((history, epoch))
        index.setdefault((coarse_bucket(history), epoch), []).append(record_id)
    successful_queries = 0
    negative_queries = 0
    for case in range(10_000):
        key = (
            rng.choice(records) if rng.random() < 0.7 else ((99, 99), rng.randrange(3))
        )
        scanned = [
            record_id for record_id, record in enumerate(records) if record == key
        ]
        located = [
            record_id
            for record_id in index.get((coarse_bucket(key[0]), key[1]), [])
            if records[record_id] == key
        ]
        assert scanned == located, (case, key, scanned, located)
        if scanned:
            successful_queries += 1
        else:
            negative_queries += 1
    assert successful_queries > 0 and negative_queries > 0
    assert max(map(len, index.values())) > 1
    return {
        "records": len(records),
        "queries": 10_000,
        "successful_queries": successful_queries,
        "negative_queries": negative_queries,
        "history_hash_modulus": 13,
        "distinct_epochs": 3,
        "occupied_coarse_buckets": len(index),
        "maximum_collision_bucket_size": max(map(len, index.values())),
        "exact_comparison_after_hash": True,
        "candidate_set_and_order_equal_to_full_scan": True,
        "status": "PASS_SPECIFICATION_INDEX",
        "claim_scope": "Reference index only; no native Quartz index, deletion, concurrency or byte-bound claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=153)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().with_name("THEORY_CHECKS153.json"),
    )
    args = parser.parse_args()
    rng = random.Random(args.seed)
    source = Path(__file__).resolve()
    results = {
        "schema": "origin153_reproducible_theory_finite_checks/v2",
        "seed": args.seed,
        "rng": "Python random.Random (MT19937)",
        "code_file": source.name,
        "code_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "reproduction_command": "python3 theory_checks153.py --seed 153 --output THEORY_CHECKS153.json",
        "ski_rental_grid": rent_or_buy_grid(),
        "kl_robust_bound": kl_robust_bound(rng),
        "colliding_exact_index": exact_index_with_collisions(rng),
        "scope": "Specification arithmetic only; not native Quartz implementation or performance validation.",
        "status": "PASS_ALL_FINITE_CHECKS",
    }
    # The previous lowercase artifact is intentionally untouched.
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
