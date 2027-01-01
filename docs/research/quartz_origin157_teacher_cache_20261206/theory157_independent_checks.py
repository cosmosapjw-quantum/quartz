"""Small independent controls for the Origin157 theory review; no Quartz execution."""

from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import numpy as np


def main():
    # Deliberately active finite sentinel and nonunit target mass.
    z = np.array([0.1, -0.2, 4.0])
    mask = np.array([1.0, 1.0, 0.0])
    p = np.array([1.7, 0.6, 0.0])
    mass, sentinel = p.sum(), -0.15

    def soft(x):
        ex = np.exp(x - np.max(x))
        return ex / ex.sum()

    def grad(x):
        return mask * (mass * soft(mask * x + (1 - mask) * sentinel) - p)

    pi = soft(mask * z + (1 - mask) * sentinel)
    covariance = np.diag(pi) - np.outer(pi, pi)
    hessian = mass * np.diag(mask) @ covariance @ np.diag(mask)
    eps = 1e-6
    finite_difference = np.column_stack(
        [
            (grad(z + eps * np.eye(3)[i]) - grad(z - eps * np.eye(3)[i])) / (2 * eps)
            for i in range(3)
        ]
    )
    error = float(np.max(np.abs(hessian - finite_difference)))
    largest = float(np.linalg.eigvalsh(hessian).max())
    assert error < 1e-9 and largest <= mass / 2 + 1e-14
    assert np.all(hessian[2] == 0) and grad(z)[2] == 0

    # The target-gradient difference has a softmax-dependent extra term
    # when masses differ. This explicitly tests the scope condition in J3.
    q = 2 * p
    actual = grad(z) - mask * (q.sum() * pi - q)
    full = mask * ((mass - q.sum()) * pi - p + q)
    assert np.max(np.abs(actual - full)) < 1e-15
    assert np.linalg.norm(full - (q - p)) > 0.1

    # An orphan at another edge affects this edge through the parent total.
    total, count, reward, c, prior, orphan_total = 10.0, 3.0, 1.0, 1.0, 0.2, 4.0
    clean = reward / count + c * prior * np.sqrt(total) / (1 + count)
    dirty = reward / count + c * prior * np.sqrt(total + orphan_total) / (1 + count)
    bound = c * prior * (np.sqrt(total + orphan_total) - np.sqrt(total)) / (1 + count)
    assert abs((dirty - clean) - bound) < 1e-16 and bound > 0

    # Two teacher roots, N*=2 each, a=(8,6), c=(3,2), tolerance=3.
    # Baseline N=(1,1) has error7; reduce error by4. Continuous greedy
    # fills root2 then1/4 of root1. Rounding is feasible but not integer optimal.
    cost = lambda n: 3 * n[0] + 2 * n[1]
    err = lambda n: 8 * (1 - n[0] / 2) + 6 * (1 - n[1] / 2)
    continuous = (F(5, 4), F(2))
    rounded = (F(2), F(2))
    feasible = [(F(a), F(b)) for a in (1, 2) for b in (1, 2) if err((F(a), F(b))) <= 3]
    integer_optimum = min(map(cost, feasible))
    assert err(continuous) == 3 and err(rounded) == 0
    assert cost(rounded) - cost(continuous) == F(9, 4) < 3
    assert integer_optimum == 8 < cost(rounded)

    root = Path(__file__).resolve().parent
    memo = root / "theory157_agent/theory_attachment_review.md"
    out = {
        "schema": "origin157_independent_theory_controls/v1",
        "status": "pass_scoped",
        "scope": "Independent finite domain controls; no native search, game, training, or performance assertion",
        "reviewed_memo_sha256": hashlib.sha256(memo.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "results": {
            "finite_sentinel_hessian_max_error": error,
            "target_mass": float(mass),
            "illegal_softmax_mass": float(pi[-1]),
            "hessian_largest": largest,
            "mass_mismatch_extra_term_required": True,
            "orphan_other_edge_score_increase": float(dirty - clean),
            "teacher_allocation_continuous_cost": str(cost(continuous)),
            "rounded_cost": str(cost(rounded)),
            "integer_optimum": str(integer_optimum),
            "rounding_excess": str(cost(rounded) - cost(continuous)),
        },
    }
    dest = root / "theory157_independent_checks_results.json"
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
