"""Behavioral checks for the standalone Origin157 Rust allocation consumer."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess


def payload(weights, costs, gradients, epsilon=0.2):
    return (
        "\n".join(
            [f"{len(weights)} {len(gradients[0])} {epsilon:.17g}"]
            + [
                " ".join(format(v, ".17g") for v in [w, c, *g])
                for w, c, g in zip(weights, costs, gradients)
            ]
        )
        + "\n"
    )


def invoke(binary, weights, costs, gradients, epsilon=0.2):
    call = subprocess.run(
        [str(binary)],
        input=payload(weights, costs, gradients, epsilon),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(call.stdout)


def objective(p, weights, costs, gradients):
    mu = [
        math.fsum(w * g[j] for w, g in zip(weights, gradients))
        for j in range(len(gradients[0]))
    ]
    variance = math.fsum(
        pi * math.fsum((w * gj / pi - mj) ** 2 for gj, mj in zip(g, mu))
        for pi, w, g in zip(p, weights, gradients)
        if pi > 0
    )
    return math.fsum(pi * c for pi, c in zip(p, costs)) * variance


def run(binary):
    binary = Path(binary)
    if not binary.is_file():
        raise AssertionError(f"Native allocation consumer absent: {binary}")
    rows = []
    rng = random.Random(1575101)
    grid_points = 0
    for case in range(16):
        g = [[rng.uniform(-2, 2) for _ in range(4)] for _ in range(3)]
        raw = [rng.uniform(0.2, 2) for _ in range(3)]
        w = [x / sum(raw) for x in raw]
        c = [10 ** rng.uniform(-1, 2) for _ in range(3)]
        got = invoke(binary, w, c, g)
        p = got["p_star"]
        mixture = got["p"]
        assert abs(sum(p) - 1) < 2e-12 and abs(sum(mixture) - 1) < 2e-12
        assert all(abs(y - (0.8 * x + 0.2 / 3)) < 1e-13 for x, y in zip(p, mixture))
        exact = objective(p, w, c, g)
        grid = min(
            objective([i / 96, j / 96, (96 - i - j) / 96], w, c, g)
            for i in range(1, 95)
            for j in range(1, 96 - i)
        )
        grid_points += 4465
        assert exact <= grid + 2e-10 * max(1, grid)
        assert abs(got["j_star"] - exact) <= 2e-11 * max(1, exact)
        assert abs(got["j"] - objective(mixture, w, c, g)) <= 2e-11 * max(1, exact)
        assert got["p_is_exact_optimum"] is False
        rows.append(
            {
                "case": case,
                "j_star": exact,
                "grid_min": grid,
                "j_mixed": got["j"],
                "j_uniform": got["j_uniform"],
            }
        )
    # A nonzero mean makes the old norm/sqrt(cost) formula a different sampler.
    w = [0.5, 0.5]
    c = [1.0, 9.0]
    g = [[1.0, 0.0], [0.0, 2.0]]
    got = invoke(binary, w, c, g)
    old = [0.6, 0.4]
    assert got["j_star"] < objective(old, w, c, g) - 1e-4
    rows.append(
        {
            "witness": "mean_subtraction_matters",
            "p_star": got["p_star"],
            "old_secondmoment_p": old,
            "j_star": got["j_star"],
            "j_old": objective(old, w, c, g),
        }
    )
    # B=0 has the independent Cauchy-Schwarz closed form.
    got = invoke(binary, [0.5, 0.5], [1.0, 9.0], [[1.0, 0.0], [-1.0, 0.0]])
    assert max(abs(x - y) for x, y in zip(got["p_star"], [0.75, 0.25])) < 1e-12
    # Zero, one active row, n=1, and zero-variance collinear weighted rows.
    for w, c, g in [
        ([0.5, 0.5], [1.0, 2.0], [[0.0, 0.0], [0.0, 0.0]]),
        ([0.5, 0.5], [1.0, 2.0], [[1.0, 0.0], [0.0, 0.0]]),
        ([1.0], [2.0], [[3.0, -4.0]]),
        ([0.2, 0.8], [1.0, 9.0], [[1.0, 0.0], [1.0, 0.0]]),
    ]:
        got = invoke(binary, w, c, g)
        assert math.isfinite(got["j_scaled"]) and got["j_scaled"] >= 0
        assert abs(sum(got["p"]) - 1) < 1e-12
        assert got["j_star_scaled"] < 1e-24
    # Common gradient and cost scaling preserves probabilities, even when J
    # cannot be represented in an unscaled IEEE-754 double.
    normal = invoke(binary, [0.3, 0.7], [2.0, 5.0], [[1.0, 2.0], [-3.0, 4.0]])
    for sg, sc in [(1e200, 1e200), (1e-200, 1e-200)]:
        scaled = invoke(
            binary, [0.3, 0.7], [2 * sc, 5 * sc], [[sg, 2 * sg], [-3 * sg, 4 * sg]]
        )
        assert (
            max(abs(x - y) for x, y in zip(normal["p_star"], scaled["p_star"])) < 2e-12
        )
        assert scaled["j_star"] is None
        assert math.isfinite(scaled["log_j_star"])
    # Contract failures must return nonzero, never a JSON NaN/Infinity.
    invalid = [
        "0 1 0.2\n",
        "1 1 NaN\n1 1 1\n",
        "1 1 0.2\n1 0 1\n",
        "1 1 0.2\n1 1 inf\n",
        "1 1 0.2\n0.5 1 1\n",
        "1 1 -0.1\n1 1 1\n",
        "1 1 0.2\n1 1 1 extra\n",
    ]
    for raw in invalid:
        call = subprocess.run([str(binary)], input=raw, text=True, capture_output=True)
        assert call.returncode != 0 and "error" in call.stderr.lower(), (raw, call)
    return {
        "schema": "quartz_allocation157_tests/v1",
        "status": "implementation_verified",
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cases": len(rows),
        "grid_points": grid_points,
        "invalid_contract_cases": len(invalid),
        "seed": 1575101,
        "rows": rows,
        "scope": "finite standalone sampler; no training or game-strength conclusion",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run(args.binary)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
