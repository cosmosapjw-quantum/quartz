"""Independent bounded review witnesses; this is not production code or Torch parity."""

from __future__ import annotations

import hashlib
import json
import platform
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def ema(values, rate):
    value = Q(0)
    for sample in values:
        value = rate * value + (1 - rate) * sample
    return value


def softsign(value):
    return value / (1 + abs(value))


def finite_ce(z, target, mask, sentinel):
    masked = np.where(mask, z, sentinel)
    maximum = masked.max()
    logsum = maximum + np.log(np.exp(masked - maximum).sum())
    return target.sum() * logsum - target @ masked


def hinge(z, gap, legal, best, sentinel):
    masked_best = np.where(best, z, sentinel)
    j = int(masked_best.argmax())
    candidate = np.where(legal, (gap + z) - masked_best[j], sentinel)
    i = int(candidate.argmax())
    return float(candidate[i]), i, j


def main():
    checks = []
    z = np.array([-3.0, 9.0, 1.0])
    target = np.array([0.4, 0.0, 0.8])
    legal = np.array([True, False, True])
    direction = np.array([0.3, 1000.0, -0.7])
    sentinel = -2.0  # deliberately carries observable denominator mass
    masked = np.where(legal, z, sentinel)
    probability = np.exp(masked - masked.max())
    probability /= probability.sum()
    pullback = legal * (target.sum() * probability - target)
    eps = 1e-6
    finite = (
        finite_ce(z + eps * direction, target, legal, sentinel)
        - finite_ce(z - eps * direction, target, legal, sentinel)
    ) / (2 * eps)
    analytic = float(pullback @ direction)
    assert abs(finite - analytic) < 1e-9 and pullback[1] == 0
    wrong_infinite = np.exp(z[legal] - z[legal].max())
    wrong_infinite /= wrong_infinite.sum()
    wrong_infinite = (target.sum() * wrong_infinite - target[legal]) @ direction[legal]
    assert abs(wrong_infinite - analytic) > 1e-3
    checks.append(
        dict(
            id="L3_finite_mask_mass",
            analytic=analytic,
            finite_difference=finite,
            absolute_error=abs(finite - analytic),
            tolerance=1e-9,
            illegal_derivative=float(pullback[1]),
            wrong_minus_infinity_derivative=float(wrong_infinite),
        )
    )

    # The valid-support restriction is substantive: a best sentinel has zero derivative.
    hz = np.array([-8.0, -6.0])
    gap = np.array([0.0, 1.0])
    legal_h = np.array([True, True])
    best = np.array([True, False])
    value, i, j = hinge(hz, gap, legal_h, best, -7.0)
    selected = np.zeros(2)
    selected[i] += float(legal_h[i])
    selected[j] -= float(legal_h[i] and best[j])
    hd = np.array([0.0, 1.0])
    hfd = (
        hinge(hz + eps * hd, gap, legal_h, best, -7.0)[0]
        - hinge(hz - eps * hd, gap, legal_h, best, -7.0)[0]
    ) / (2 * eps)
    assert i == j == 1 and abs(hfd - 1) < 1e-9 and selected.tolist() == [0, 1]
    checks.append(
        dict(
            id="L3_invalid_best_sentinel",
            value=value,
            upper_index=i,
            best_index=j,
            selected_best_valid=bool(best[j]),
            generalized_pullback=selected.tolist(),
            finite_difference=hfd,
            restricted_formula_directional_value=0,
        )
    )

    # Actual float32 expression creates a max tie that the real-arithmetic rewrite lacks.
    fz = np.array([1, 2, -(2**28)], dtype=np.float32)
    fg = np.array([1, 1, 0], dtype=np.float32)
    fb = fz[2]
    actual = (fg + fz) - fb
    rewritten_index = int((fg + fz).argmax())
    actual_index = int(actual.argmax())
    assert actual_index == 0 and rewritten_index == 1 and actual[0] == actual[1]
    checks.append(
        dict(
            id="L3_float32_tie_order",
            logits=fz.tolist(),
            gap=fg.tolist(),
            best_index=2,
            actual_array=actual.tolist(),
            actual_selected_index=actual_index,
            rewritten_selected_index=rewritten_index,
            scope="NumPy float32 counterexample; no Torch execution",
        )
    )

    x = (Q(4, 5), Q(-1), Q(3, 10))
    raw_em = [ema(tuple(softsign(v) for v in x), rate) for rate in (Q(1, 2), Q(3, 4))]
    assert all(v != 0 for v in raw_em)
    X = tuple(Q(1, 2) + v / 4 for v in x)
    Yp, Ym = X, tuple(Q(1, 2) - v / 4 for v in x)
    for rate in (Q(1, 2), Q(3, 4)):
        assert ema(Yp, rate) == ema(Ym, rate) == ema(X, rate)
    qp = ema(tuple(a * b for a, b in zip(X, Yp)), Q(1, 2))
    qm = ema(tuple(a * b for a, b in zip(X, Ym)), Q(1, 2))
    assert (qp, qm) == (Q(31, 128), Q(25, 128))
    for v in (*X, *Yp, *Ym):
        raw = v / (1 - v)
        assert 0 < v < 1 and 0 <= raw <= 16 and softsign(raw) == v
    checks.append(
        dict(
            id="L9_witness_domain",
            generic_x=list(map(str, x)),
            softsign_of_generic_x_marginal_states=list(map(str, raw_em)),
            normalized_positive_X=list(map(str, X)),
            normalized_positive_Yminus=list(map(str, Ym)),
            positive_product_states=[str(qp), str(qm)],
            finite_nonnegative_raw_preimages_within_0_16=True,
            actual_Quartz_header_feasibility="unverified",
        )
    )

    # Independent symbolic algebra via rational matrix multiplication at boundary-rich triples.
    triples = [
        (Q(1), Q(1), Q(0)),
        (Q(1, 2), Q(1), Q(1, 2)),
        (Q(1, 1000000), Q(1, 1000000), Q(0)),
        (Q(1, 4), Q(1, 2), Q(3, 4)),
        (Q(1, 5), Q(2, 3), Q(1, 3)),
    ]
    contracts = []
    for a, b, c in triples:
        A = ((1 - a - c, c), (b, 1 - b))
        A2 = [
            [sum(A[i][k] * A[k][j] for k in range(2)) for j in range(2)]
            for i in range(2)
        ]
        rows = [sum(row) for row in A2]
        assert rows == [1 - a * (2 - a - c), 1 - a * b]
        assert max(rows) == 1 - a * b and 0 <= max(rows) < 1
        # Four corners suffice for an affine map's coordinate interval extrema.
        for s in ((Q(0), Q(0)), (Q(0), Q(1)), (Q(1), Q(0)), (Q(1), Q(1))):
            for u in (Q(0), Q(1)):
                new = [
                    sum(A[i][j] * s[j] for j in range(2)) + (a * u if i == 0 else 0)
                    for i in range(2)
                ]
                assert all(0 <= value <= 1 for value in new)
        contracts.append(
            dict(parameters=list(map(str, (a, b, c))), two_step_norm=str(max(rows)))
        )
    # Different forcing sequences cannot satisfy the same-input difference contraction.
    a, b, c = Q(1, 2), Q(1, 2), Q(0)
    initial_difference = Q(0)
    first_difference_under_inputs_zero_and_one = a
    assert first_difference_under_inputs_zero_and_one > initial_difference
    checks.append(
        dict(
            id="L10_fixed_parameter_same_forcing",
            boundary_cases=contracts,
            different_forcing_from_equal_initial_states_difference=str(
                first_difference_under_inputs_zero_and_one
            ),
            no_parameter_family_uniform_factor_without_positive_ab_lower_bound=True,
        )
    )

    names = [
        "origin156_build/theory_agent/THEORY156.md",
        "origin156_build/theory_agent/THEORY156.json",
        "origin156_build/theory_agent/check_theory156.py",
        "origin156_build/theory_agent/finite_run156/manifest.json",
        "origin156_build/theory_agent/finite_run156/results.json",
        "origin155_build/research155.py",
        "origin155_build/learning_agent/fit155.py",
        "origin155_build/native_code/src/mcts/memory155.rs",
        "origin155_build/native_code/src/mcts/state152.rs",
        "origin156_build/parent_source/src/mcts/hetero139_nn.rs",
        "origin156_build/native_agent/DESIGN156.md",
    ]
    artifacts = [
        {"path": name, "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}
        for name in names
    ]
    result = dict(
        schema="origin156_independent_theory_review_checks/v1",
        status="finite_assertions_verified",
        python=platform.python_version(),
        numpy=np.__version__,
        random_samples=0,
        evidence_scope="Hand-selected counterexamples and exact rational witnesses, not universal numerical proof",
        production_changes=False,
        torch_or_native_execution=False,
        artifacts=artifacts,
        checks=checks,
    )
    output = Path(__file__).with_name("THEORY_REVIEW_CHECKS156.json")
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"status": result["status"], "checks": len(checks), "output": str(output)}
        )
    )


if __name__ == "__main__":
    main()
