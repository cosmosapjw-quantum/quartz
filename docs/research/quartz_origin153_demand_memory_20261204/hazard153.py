#!/usr/bin/env python3
"""Conditional finite-horizon retention model; not a fitted153 controller."""

from pathlib import Path
import itertools, json, math


def expected_alive_time(epoch_hazard, horizon):
    assert math.isfinite(epoch_hazard) and epoch_hazard >= 0
    assert math.isfinite(horizon) and horizon >= 0
    return (
        horizon
        if epoch_hazard == 0
        else -math.expm1(-epoch_hazard * horizon) / epoch_hazard
    )


def expected_cpu_profit(
    hit_rate, mean_hit_gain, holding_cpu_rate, epoch_hazard, horizon, write_cpu
):
    values = (
        hit_rate,
        mean_hit_gain,
        holding_cpu_rate,
        epoch_hazard,
        horizon,
        write_cpu,
    )
    assert all(math.isfinite(x) for x in values)
    assert min(hit_rate, holding_cpu_rate, epoch_hazard, horizon, write_cpu) >= 0
    return (hit_rate * mean_hit_gain - holding_cpu_rate) * expected_alive_time(
        epoch_hazard, horizon
    ) - write_cpu


def verify():
    cases = 0
    for lam, g, c, mu, t, w in itertools.product(
        (0.0, 0.1, 1.0, 2.0),
        (-1e-6, 0.0, 5e-6, 50e-6),
        (0.0, 1e-5),
        (0.0, 0.01, 0.1, 1.0),
        (0.0, 0.1, 1.0, 30.0),
        (0.0, 1e-4),
    ):
        alive = expected_alive_time(mu, t)
        profit = expected_cpu_profit(lam, g, c, mu, t, w)
        assert 0 <= alive <= t + 1e-12
        if lam * g <= c:
            assert profit <= -w + 1e-15
        if not t:
            assert profit == -w
        if not mu:
            assert abs(profit - ((lam * g - c) * t - w)) < 1e-15
        cases += 1
    assert abs(expected_alive_time(1e-12, 30.0) - 30.0) < 1e-8
    assert all(
        expected_alive_time(a, 30.0) >= expected_alive_time(b, 30.0)
        for a, b in zip((0.0, 0.01, 0.1, 1.0), (0.01, 0.1, 1.0, 10.0))
    )
    example = {
        "hit_rate_per_wall_second": 2.0,
        "mean_cpu_seconds_saved_per_hit": 50e-6,
        "holding_cpu_seconds_per_wall_second": 10e-6,
        "epoch_hazard_per_wall_second": 0.1,
        "horizon_wall_seconds": 30.0,
        "extra_write_cpu_seconds": 100e-6,
    }
    gain = expected_cpu_profit(2.0, 50e-6, 10e-6, 0.1, 30.0, 100e-6)
    return {
        "schema": "origin153_epoch_hazard_retention_prototype/v1",
        "status": "derived_and_numerically_checked_not_fitted",
        "formula": "E[netCPU]=(lambda*g-h)*(1-exp(-mu*H))/mu-w; atmu0 replace factor byH",
        "conditions": [
            "single exact epoch/context record",
            "Poisson compatible-hit arrivals with constant rate lambda",
            "independent exponential irreversible epoch invalidation at rate mu",
            "fixed expected net hit saving g and holdingCPUrate h; once-only extra writeCPUw",
            "finite horizonH; no intervening capacity eviction or additional maintenance outsideh,w",
        ],
        "checks": {
            "grid_cases": cases,
            "nonpositive_net_rate_never_pays_positive_write": True,
            "zero_horizon": True,
            "zero_hazard_limit": True,
            "stable_expm1_near_zero": True,
            "survival_time_decreases_with_hazard": True,
        },
        "example": {**example, "expected_net_cpu_seconds": gain},
        "scope": [
            "wall-time rates and CPU-time gains have distinct units",
            "g is a conditional expected gain, not an old forward duration certified as counterfactual",
            "already acquired records use incremental w=0 to avoid charging sunk writes twice",
            "Poisson/hazard assumptions are not established by the153fixed pilot",
            "no production admission/retention change and no new performance credit",
        ],
    }


if __name__ == "__main__":
    x = verify()
    (Path(__file__).resolve().parent / "C10_HAZARD153.json").write_text(
        json.dumps(x, indent=2) + "\n"
    )
    print(json.dumps(x))
