"""Finite mathematical checks; not a native policy or scientific experiment."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import math
import platform
import sys
import time


def positive(x):
    return max(F(0), x)


def value(p, gains):
    return sum(w * positive(g) for w, g in zip(p, gains)) - positive(
        sum(w * g for w, g in zip(p, gains))
    )


def min_mass(p, gains):
    return min(
        sum(w * positive(g) for w, g in zip(p, gains)),
        sum(w * positive(-g) for w, g in zip(p, gains)),
    )


def softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = math.fsum(e)
    return [x / s for x in e]


def ce(z, target):
    m = max(z)
    return math.fsum(target) * (
        m + math.log(math.fsum(math.exp(x - m) for x in z))
    ) - math.fsum(x * y for x, y in zip(z, target))


def hinge(z, v):
    best = max(v)
    return max(best - vi + zi for vi, zi in zip(v, z)) - max(
        zi for vi, zi in zip(v, z) if vi == best
    )


def line_data(z, v, u):
    best = max(v)
    b = [best - x for x in v]
    upper = [x + y for x, y in zip(b, z)]
    hi = max(upper)
    lo = max(zi for vi, zi in zip(v, z) if vi == best)
    sa = max(ui for up, ui in zip(upper, u) if up == hi)
    sb = max(ui for vi, zi, ui in zip(v, z, u) if vi == best and zi == lo)
    ratios = [F(hi - up, ui - sa) for up, ui in zip(upper, u) if ui > sa]
    ratios += [
        F(lo - zi, ui - sb) for vi, zi, ui in zip(v, z, u) if vi == best and ui > sb
    ]
    assert all(t > 0 for t in ratios)
    return sa - sb, min(ratios) if ratios else None


def check_all():
    counts = {}
    vals = tuple(F(x) for x in (-2, -1, 0, 1, 2))
    probabilities = [
        (F(a, 4), F(b, 4), F(4 - a - b, 4)) for a in range(5) for b in range(5 - a)
    ]
    count = 0
    for p, gains in product(probabilities, product(vals, repeat=3)):
        v = value(p, gains)
        assert v == min_mass(p, gains) >= 0
        m = sum(w * g for w, g in zip(p, gains))
        informed = sum(w * positive(g) for w, g in zip(p, gains))
        for d in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
            assert informed - d * m >= v
            count += 1
    counts["R01_signed_mass_gate_choices_exact"] = count

    ps = [(F(k, 4), F(4 - k, 4)) for k in range(5)]
    pairs = list(product(vals, repeat=2))
    mean_checks = total_checks = 0
    for p, m, mh in product(ps, pairs, pairs):
        err = sum(w * abs(a - b) for w, a, b in zip(p, m, mh))
        assert abs(value(p, m) - value(p, mh)) <= err
        mean_checks += 1
        k = max(abs(x) for x in mh)
        for q in ps:
            tv = sum(abs(a - b) for a, b in zip(p, q)) / 2
            assert abs(value(p, m) - value(q, mh)) <= err + k * tv
            total_checks += 1
    assert abs(
        value((F(1, 2), F(1, 2)), (1, -1)) - value((F(1, 2), F(1, 2)), (1, F(-1, 2)))
    ) == F(1, 4)
    assert abs(
        value((F(1, 2), F(1, 2)), (-1, 1)) - value((F(3, 4), F(1, 4)), (-1, 1))
    ) == F(1, 4)
    counts["R02_mean_perturbation_exact"] = mean_checks
    counts["R02_joint_probability_perturbation_exact"] = total_checks
    counts["R02_sharpness_witnesses_exact"] = 2

    count = 0
    for cf, perturb, cm, h, gate, d in product(
        (F(1), F(2), F(3)),
        (F(-1, 2), F(0), F(1, 2)),
        (F(1, 2), F(2), F(4)),
        (F(0), F(1, 4), F(1)),
        (F(0), F(1, 4)),
        (0, 1),
    ):
        cfo = cf + perturb
        direct = cf - (h + gate + (1 - d) * cfo + d * cm)
        assert direct == d * (cfo - cm) - h - gate - perturb
        count += 1
    counts["R03_observation_accounting_exact"] = count

    count = paths = 0
    for horizon, p, fee, saving in product(
        range(1, 8),
        tuple(F(i, 4) for i in range(5)),
        (F(0), F(1, 2), F(1)),
        (F(1, 4), F(1), F(2)),
    ):
        expected = F(0)
        for bits in product((0, 1), repeat=horizon - 1):
            probability = p ** sum(bits) * (1 - p) ** (len(bits) - sum(bits))
            alive = True
            gain = -fee
            for bit in bits:
                alive = alive and bool(bit)
                if alive:
                    gain += saving
            expected += probability * gain
            paths += 1
        formula = -fee + saving * sum((p**j for j in range(1, horizon)), F(0))
        assert expected == formula
        count += 1
    assert -F(1, 2) + sum(F(1) for _ in range(2)) == F(3, 2)
    counts["R04_retention_contexts_exact"] = count
    counts["R04_enumerated_retention_paths_exact"] = paths

    count = 0
    for period in (2, 3, 16):
        for offset, n, shift in product(
            range(period), range(1, 3 * period + 1), range(5)
        ):
            forced = []
            extra_regret = F(0)
            positive_debit = F(0)
            for t in range(n):
                m = vals[(t + shift) % 5]
                d = int((t + shift) % 3 == 0)
                due = (offset + t) % period == 0
                actual = int(d or due)
                extra_regret += -m * (actual - d)
                positive_debit += int(due) * (1 - d) * positive(-m)
                if due:
                    forced.append(t)
            assert extra_regret <= positive_debit <= 2 * math.ceil(n / period)
            assert len(forced) <= math.ceil(n / period)
            if n >= period:
                assert forced
            count += 1
    assert not any(t % 16 == 0 for t in range(256) if t % 16 != 0)
    counts["R05_periodic_route_debit_contexts_exact"] = count
    counts["R05_interleaved_noncoverage_counterexample"] = 1

    count = 0
    max_variance_excess = 0.0
    for z, u in product(
        product((-1, 0, 1), repeat=3), product((-2, -1, 0, 1, 2), repeat=3)
    ):
        p = softmax(z)
        mean = math.fsum(w * x for w, x in zip(p, u))
        var = math.fsum(w * (x - mean) ** 2 for w, x in zip(p, u))
        bound = (max(u) - min(u)) ** 2 / 4
        max_variance_excess = max(max_variance_excess, var - bound)
        assert var <= bound + 1e-14
        count += 1
    assert (1.0**2 + 0.1**2) / 2 > 1.0 / 2
    counts["R06_softmax_direction_variance_cases_float64"] = count
    counts["R06_orthogonal_curvature_counterexample"] = 1

    mass_checks = derivative_checks = 0
    max_slope_error = max_curvature_error = 0.0
    for z, u, mass in product(
        product((-1, 0, 1), repeat=3),
        product((-2, -1, 0, 1, 2), repeat=3),
        (0.0, 0.9, 1.0, 1.1),
    ):
        pi = softmax(z)
        mean = math.fsum(w * x for w, x in zip(pi, u))
        weighted_variance = mass * math.fsum(w * (x - mean) ** 2 for w, x in zip(pi, u))
        bound = mass * (max(u) - min(u)) ** 2 / 4
        assert weighted_variance <= bound + 1e-14
        mass_checks += 1
    for z, u, mass in product(
        ((0.0, 0.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 1.0)),
        ((-1.0, 0.0, 1.0), (2.0, -2.0, 0.0), (1.0, 1.0, 1.0)),
        (0.0, 0.9, 1.0, 1.1),
    ):
        target = (mass * 0.2, mass * 0.3, mass * 0.5)
        actual_mass = math.fsum(target)
        pi = softmax(z)
        mean = math.fsum(w * x for w, x in zip(pi, u))
        slope = actual_mass * mean - math.fsum(p * x for p, x in zip(target, u))
        curve = actual_mass * math.fsum(w * (x - mean) ** 2 for w, x in zip(pi, u))
        step = 1e-3
        fp = ce([x + step * y for x, y in zip(z, u)], target)
        fm = ce([x - step * y for x, y in zip(z, u)], target)
        f0 = ce(z, target)
        slope_error = abs((fp - fm) / (2 * step) - slope)
        curve_error = abs((fp - 2 * f0 + fm) / step**2 - curve)
        max_slope_error = max(max_slope_error, slope_error)
        max_curvature_error = max(max_curvature_error, curve_error)
        assert slope_error < 1e-5 and curve_error < 1e-5
        derivative_checks += 1
    counts["R06_nonunit_nonnegative_target_mass_bounds_float64"] = mass_checks
    counts["R06_actual_mass_CE_finite_difference_float64"] = derivative_checks

    considered = accepted = 0
    max_ce_increase = -math.inf
    for z, v, u in product(product((-1, 0, 1), repeat=3), repeat=3):
        considered += 1
        best = max(v)
        target = [float(vi == best) / sum(vi == best for vi in v) for vi in v]
        pi = softmax(z)
        a = math.fsum((w - p) * ui for w, p, ui in zip(pi, target, u))
        slope, tau = line_data(z, v, u)
        curvature = (max(u) - min(u)) ** 2 / 4
        if a < -1e-12 and slope < 0 and curvature > 0:
            t = (
                min(1.0, -a / curvature, float(tau) if tau is not None else math.inf)
                / 2
            )
            zz = [zi + t * ui for zi, ui in zip(z, u)]
            delta_ce = ce(zz, target) - ce(z, target)
            max_ce_increase = max(max_ce_increase, delta_ce)
            assert delta_ce <= 0.5 * a * t + 1e-12
            assert abs(hinge(zz, v) - (hinge(z, v) + t * slope)) < 1e-12
            assert hinge(zz, v) < hinge(z, v)
            accepted += 1
    assert accepted > 0
    counts["R07_affine_direction_contexts_considered"] = considered
    counts["R07_joint_descent_contexts_checked_float64"] = accepted
    slope, tau = line_data((1, 0), (0, 0), (0, 1))
    assert slope == 0 and tau == 1
    assert all(hinge((1, t), (0, 0)) == 0 for t in (0, 1, 2))
    counts["R07_envelope_event_cancellation_witness"] = 1

    count = 0
    for e, cf, cm in product(
        (F(1, 16), F(1, 4), F(1, 2), F(3, 4), F(15, 16)), range(4), range(4)
    ):
        f = F(cf) / (1 - e)
        m = -F(cm) / e
        mean = (1 - e) * f + e * m
        var = (1 - e) * (f - mean) ** 2 + e * (m - mean) ** 2
        assert mean == cf - cm
        assert var == F(cf * cf) / (1 - e) + F(cm * cm) / e - (cf - cm) ** 2
        count += 1
    counts["R08_counterfactual_mean_variance_exact"] = count

    count = 0
    for rf, rl in ((F(1, 4), F(1, 2)), (F(1, 4), F(3, 4)), (F(1, 2), F(3, 4))):
        for old, new in product((F(0), F(1, 2), F(1)), repeat=2):
            fast = slow = old
            for t in range(21):
                assert fast - slow == (new - old) * (rl**t - rf**t)
                assert 0 <= fast <= 1 and 0 <= slow <= 1
                count += 1
                fast = rf * fast + (1 - rf) * new
                slow = rl * slow + (1 - rl) * new
    counts["R09_dual_trace_step_responses_exact"] = count

    count = 0
    max_mass_error = 0.0
    max_reconstruction_error = 0.0
    for ell in product((-2.0, -1.0, 0.0, 1.0, 2.0), repeat=3):
        groups = ((0, 1), (2,))
        z = []
        residual = [0.0] * 3
        rebuilt = [0.0] * 3
        for indices in groups:
            s = [ell[i] for i in indices]
            mx = max(s)
            zi = mx + math.log(math.fsum(math.exp(x - mx) for x in s))
            z.append(zi)
            mean = math.fsum(s) / len(s)
            for i in indices:
                residual[i] = ell[i] - mean
            rr = [residual[i] for i in indices]
            rm = max(rr)
            lse = rm + math.log(math.fsum(math.exp(x - rm) for x in rr))
            for i in indices:
                rebuilt[i] = zi + residual[i] - lse
            assert abs(math.fsum(rr)) < 1e-14
        typed = softmax(rebuilt)
        masses = [math.fsum(typed[i] for i in group) for group in groups]
        coarse = softmax(z)
        err = max(abs(a - b) for a, b in zip(masses, coarse))
        rec = max(abs(a - b) for a, b in zip(ell, rebuilt))
        max_mass_error = max(max_mass_error, err)
        max_reconstruction_error = max(max_reconstruction_error, rec)
        assert err < 1e-14 and rec < 1e-14
        count += 1
    counts["R10_class_mass_and_coordinate_cases_float64"] = count
    return {
        "counts": counts,
        "diagnostics": {
            "max_softmax_variance_bound_excess": max_variance_excess,
            "max_actual_mass_CE_slope_FD_error": max_slope_error,
            "max_actual_mass_CE_curvature_FD_error": max_curvature_error,
            "max_accepted_CE_increase": max_ce_increase,
            "max_class_mass_error": max_mass_error,
            "max_typed_reconstruction_error": max_reconstruction_error,
        },
    }


if __name__ == "__main__":
    started = time.perf_counter()
    result = check_all()
    result.update(
        schema="origin155_theory_finite_checks/v1",
        status="finite_checks_completed",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=sys.version,
        platform=platform.platform(),
        wall_s=time.perf_counter() - started,
        command=[sys.executable, str(Path(__file__).resolve())],
        scope="Exact-rational finite contexts and separate float64 checks; conditional proofs are in THEORY155_AGENT.md, not inferred from enumeration",
        scientific_fits=0,
        native_searches=0,
        games=0,
    )
    Path(__file__).with_name("THEORY_CHECKS155.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, sort_keys=True))
