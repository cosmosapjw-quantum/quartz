"""Finite witnesses for the actual closing-diagnostic pure functions."""

import ast
import itertools
import math
from pathlib import Path
import unittest


source = Path(__file__).with_name("closing_diagnostics155.py")
tree = ast.parse(source.read_text())
functions = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in ("sharp_box", "conditional_payback")
]
namespace = {"math": math}
exec(
    compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace
)
sharp_box = namespace["sharp_box"]
conditional_payback = namespace["conditional_payback"]


def test_shared_censored_baseline_cancels_but_distinct_baseline_does_not():
    shared = sharp_box(
        [("A", 1, 1, 1), ("F", -1, -1, 1), ("B", -1, 0, 0), ("F", 1, -1, 1)]
    )
    independent = sharp_box(
        [("A", 1, 1, 1), ("F1", -1, -1, 1), ("B", -1, 0, 0), ("F2", 1, -1, 1)]
    )
    assert (shared["lower"], shared["upper"]) == (1, 1)
    assert (independent["lower"], independent["upper"]) == (-1, 3)


def test_box_endpoints_equal_independent_corner_enumeration():
    intervals = ((-2, 1), (0, 3), (-1, 2))
    for coefficients in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        terms = [(str(i), c, *intervals[i]) for i, c in enumerate(coefficients)]
        values = [
            sum(c * v for c, v in zip(coefficients, corner))
            for corner in itertools.product(*intervals)
        ]
        actual = sharp_box(terms)
        assert (actual["lower"], actual["upper"]) == (min(values), max(values))


def test_shared_information_intersection_and_conflict():
    result = sharp_box([("x", 2, -2, 4), ("x", -1, 1, 3)])
    assert (result["lower"], result["upper"]) == (1, 3)
    try:
        sharp_box([("x", 1, 0, 1), ("x", 1, 2, 3)])
    except AssertionError as error:
        assert "incompatible" in str(error)
    else:
        raise AssertionError("contradictory variable intervals were accepted")


def test_observed_setup_yields_only_one_sided_bound():
    result = conditional_payback(100, 3, (0, 33, 34, 100))
    assert result["necessary_strict_positive_cell_count_using_observed_setup"] == 34
    assert result["upper_bound_on_total_benefit_ns"]["33"] == -1
    assert result["upper_bound_on_total_benefit_ns"]["34"] == 2
    # Omitted setup of1000 destroys repayment despite a positive upper bound.
    assert 34 * 3 - 1100 < 0
    assert (
        conditional_payback(100, -3, (100,))[
            "necessary_strict_positive_cell_count_using_observed_setup"
        ]
        is None
    )


def test_positive_geometric_score_does_not_imply_additive_savings():
    candidate = (0.1, 5.0)
    score = -sum(math.log2(v) for v in candidate) / 2
    saving = sum(1 - v for v in candidate) / 2
    assert math.isclose(score, 0.5) and math.isclose(saving, -1.55)


if __name__ == "__main__":
    suite = unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
