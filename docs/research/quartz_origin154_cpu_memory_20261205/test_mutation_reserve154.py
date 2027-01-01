"""Finite independent checks for reserve154 algebra; no game/NN performance claim."""

import itertools
import json
import math
from fractions import Fraction as Q
from pathlib import Path
import mutation_reserve154 as M


def exact_hinge(v, z):
    best = max(v)
    zbest = max(zi for vi, zi in zip(v, z) if vi == best)
    return max(best - vi + zi for vi, zi in zip(v, z)) - zbest


def run_checks():
    counts = {}
    n = 0
    for v in itertools.product((-1, 0, 1), repeat=3):
        for z in itertools.product((-1, 0, 1), repeat=3):
            for u in itertools.product((-1, 0, 1), repeat=3):
                out = M.hinge_line_model(v, z, u)
                tau = out["affine_until"]
                eta = Q(1, 8) if math.isinf(tau) else min(Q(1, 8), Q(tau) / 2)
                hz = exact_hinge(v, z)
                moved = exact_hinge(v, tuple(Q(zi) + eta * ui for zi, ui in zip(z, u)))
                assert moved == hz + eta * Q(out["right_derivative"])
                n += 1
    counts["hinge_exact_rational_line_checks"] = n
    # A single arbitrary active pair (i=0,j=0) reports slope0, whereas another
    # active numerator branch immediately wins and the true right slope is1.
    # This illustrates a nonsmooth derivative distinction, not a154 driver bug.
    tied = M.hinge_line_model((0, 0, -1), (0, 0, -1), (0, -1, 1))
    assert tied["right_derivative"] == 1 and tied["hinge"] == 0
    # A non-best branch overtakes after 1/2; extrapolating past it is invalid.
    switch = M.hinge_line_model((0, -1), (2, 0), (0, 2))
    assert switch["affine_until"] == 0.5
    assert exact_hinge((0, -1), (2, 2)) != switch["hinge"] + switch["right_derivative"]
    counts["hinge_explicit_tie_and_switch_counterchecks"] = 2
    n = 0
    for gains in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        result = M.replication_admission(gains)
        for a in range(5):
            for b in range(5 - a):
                p = (Q(a, 4), Q(b, 4), Q(4 - a - b, 4))
                mixture = sum(pi * gi for pi, gi in zip(p, gains))
                assert min(gains) <= mixture <= max(gains)
                if result["admit"]:
                    assert mixture > 0
                n += 1
    counts["replication_exact_convex_mixtures"] = n
    n = 0
    for d in (0.0, 0.25, 0.5, 1.0):
        for gain in (-2.0, 0.0, 2.0):
            for tax in (0.0, 1.0, 3.0):
                result = M.paid_query_gate_gain(d, gain, tax)
                assert result - d * (gain - tax) == -(1 - d) * tax
                if d == 0:
                    assert result == -tax
                n += 1
    counts["paid_gate_bypass_scope_checks"] = n
    n = 0
    for ids in ((0,), (0, 0), (0, 1), (0, 0, 1), (0, 1, 0, 1), (0, 0, 0, 1)):
        for logits in itertools.product((-1.0, 0.0, 1.0), repeat=len(ids)):
            parts = M.typed_residual_decompose(ids, logits)
            recovered = M.typed_residual_reconstruct(parts)
            assert max(abs(a - b) for a, b in zip(logits, recovered)) < 1e-12
            for i in set(ids):
                assert (
                    abs(math.fsum(r for j, r in zip(ids, parts["residual"]) if j == i))
                    < 1e-12
                )
            assert parts["new_degrees_of_freedom"] == len(ids) - len(set(ids))
            n += 1
    counts["typed_residual_roundtrip_and_zero_sum"] = n
    scores = (1.0, -1.0, 0.0)
    parts = M.typed_residual_decompose((0, 0, 1), scores)
    assert M.typed_residual_reconstruct(parts).index(max(scores)) == 0
    assert max(scores) - max(min(scores[:2]), scores[2]) == 1.0
    counts["alias_floor_removed_by_typed_coordinates_witness"] = 1
    n = 0
    for a in range(5):
        p = (Q(a, 4), Q(4 - a, 4))
        for m in itertools.product(range(-3, 4), repeat=2):
            mean = sum(pi * mi for pi, mi in zip(p, m))
            voi = sum(pi * max(mi, 0) for pi, mi in zip(p, m)) - max(mean, 0)
            identity = (sum(pi * abs(mi) for pi, mi in zip(p, m)) - abs(mean)) / 2
            bound = sum(pi * abs(mi - mean) for pi, mi in zip(p, m)) / 2
            assert 0 <= voi == identity <= bound
            output = M.paid_feature_value(p, m, Q(1, 4))
            assert output["conditional_oracle_value"] == float(voi)
            assert output["buy"] == (voi > Q(1, 4))
            for e in itertools.product((-1, 0, 1), repeat=2):
                changed = tuple(mi + ei for mi, ei in zip(m, e))
                other = M.paid_feature_value(
                    p, changed, 0.0, tuple(abs(ei) for ei in e)
                )
                assert (
                    abs(other["conditional_oracle_value"] - voi)
                    <= other["assumed_error_radius"]
                )
                n += 1
    counts["paid_feature_identity_and_error_checks"] = n
    # Same-sign routing means carry no information value despite varying scores.
    assert M.paid_feature_value((0.5, 0.5), (1.0, 3.0), 0.01)["buy"] is False
    for call in (
        lambda: M.hinge_line_model((0,), (math.nan,), (1,)),
        lambda: M.replication_admission(()),
        lambda: M.typed_residual_decompose((0, 0), (1,)),
        lambda: M.paid_feature_value((0.5, 0.4), (1, -1), 0),
    ):
        try:
            call()
            raise AssertionError("invalid input accepted")
        except ValueError:
            pass
    counts["invalid_input_contract_checks"] = 4
    return {
        "status": "finite_checks_passed",
        "counts": counts,
        "scope": "pure reserve operators; no campaign, NN training, generalization, or strength evidence",
    }


if __name__ == "__main__":
    print(json.dumps(run_checks(), sort_keys=True))
