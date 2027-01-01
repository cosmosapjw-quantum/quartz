"""Pure reserve operators for the next Quartz experiment; not deployed in154.

Inputs are explicit finite numerical arrays. None of these functions reads held-out
outcomes, launches a search, changes a model, or grants MathHarness credit.
The algebraic statements use exact real arithmetic; these float implementations
have only the finite checks recorded in MUTATION_CLOSE154.json.
"""

import math
from collections import defaultdict


def _finite(values, name):
    out = tuple(float(x) for x in values)
    if not out or not all(math.isfinite(x) for x in out):
        raise ValueError(name + " must be nonempty and finite")
    return out


def hinge_line_model(class_values, logits, direction):
    """Right derivative and first affine-segment endpoint of the tied alias hinge.

    Class values are frozen worst-member reference scores, not true game values.
    This model is exact only for a straight line in logits (for example, a final
    linear-head update with features fixed). It is not a full-network step bound.
    """
    v = _finite(class_values, "class_values")
    z = _finite(logits, "logits")
    u = _finite(direction, "direction")
    if len(v) != len(z) or len(v) != len(u):
        raise ValueError("array lengths differ")
    vmax = max(v)
    best = tuple(i for i, x in enumerate(v) if x == vmax)
    upper = tuple(vmax - x + zi for x, zi in zip(v, z))
    upper_max = max(upper)
    best_max = max(z[i] for i in best)
    active_upper = tuple(i for i, x in enumerate(upper) if x == upper_max)
    active_best = tuple(i for i in best if z[i] == best_max)
    slope_upper = max(u[i] for i in active_upper)
    slope_best = max(u[i] for i in active_best)
    switches = [
        (upper_max - upper[i]) / (u[i] - slope_upper)
        for i in range(len(v))
        if u[i] > slope_upper
    ]
    switches.extend(
        (best_max - z[i]) / (u[i] - slope_best) for i in best if u[i] > slope_best
    )
    endpoint = min(switches, default=math.inf)
    assert endpoint > 0
    return {
        "hinge": upper_max - best_max,
        "right_derivative": slope_upper - slope_best,
        "affine_until": endpoint,
        "active_upper": active_upper,
        "active_best": active_best,
        "interpretation": "logit-line model; no nonlinear-network or strength guarantee",
    }


def replication_admission(allin_gains):
    """Select a COMPLETE candidate pipeline against F over a finite environment hull.

    The outer choice executes either complete A (M or G) or complete F; it is
    NOT the internal154 memory_admit action after paying G's gate. Input gains
    C_F-C_A already include every A controller/feature/runtime cost. Any outer
    selection cost cancels only against a comparator paying the same cost;
    comparison with bare F must additionally charge that outer cost.
    Observed means give a finite plug-in hull, not future coverage.
    """
    gains = _finite(allin_gains, "allin_gains")
    lower, upper = min(gains), max(gains)
    admit = lower > 0
    return {
        "admit": admit,
        "worst_mixture_gain": lower,
        "best_mixture_gain": upper,
        "chosen_worst_gain": lower if admit else 0.0,
        "decision_scope": "outer complete-pipeline choice with common charged selection cost cancelled",
        "future_coverage_claim": False,
    }


def paid_query_gate_gain(admission_probability, retrieval_gain, paid_gate_cost):
    """Internal paid154 gate: d*(C_F-C_M)-g, including g on bypass.

    This is distinct from selecting whether to execute a complete G pipeline.
    Retrieval gain excludes gate CPU here; all three scalar inputs must use the
    same context and cost unit. Observed realized values do not imply forecasts.
    """
    d, m, g = _finite(
        (admission_probability, retrieval_gain, paid_gate_cost), "gate inputs"
    )
    if not 0 <= d <= 1 or g < 0:
        raise ValueError("admission must be a probability and gate cost nonnegative")
    return d * m - g


def typed_residual_decompose(policy_indices, typed_logits):
    """Exact coordinate split l_a = z_phi(a) - log(m_phi(a)) + r_a.

    Each residual fiber has sum zero. The new degrees of freedom are |A|-|I|;
    zero residual recovers the existing multiplicity-corrected class decoder.
    A model would still need causal typed-action features and prospective fitting.
    """
    ids = tuple(policy_indices)
    logits = _finite(typed_logits, "typed_logits")
    if len(ids) != len(logits) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(
            "policy indices must be nonnegative integers of matching length"
        )
    groups = defaultdict(list)
    for a, i in enumerate(ids):
        groups[i].append(a)
    base, residual = {}, [0.0] * len(ids)
    for i, actions in groups.items():
        mean = math.fsum(logits[a] for a in actions) / len(actions)
        base[i] = mean + math.log(len(actions))
        for a in actions:
            residual[a] = logits[a] - mean
    return {
        "policy_indices": ids,
        "class_logits": base,
        "residual": tuple(residual),
        "multiplicity": {i: len(a) for i, a in groups.items()},
        "new_degrees_of_freedom": len(ids) - len(groups),
    }


def typed_residual_reconstruct(parts):
    return tuple(
        parts["class_logits"][i] - math.log(parts["multiplicity"][i]) + r
        for i, r in zip(parts["policy_indices"], parts["residual"])
    )


def paid_feature_value(
    probabilities, conditional_gains, incremental_cost, mean_error_bounds=None
):
    """Oracle value of acquiring a causal feature before choosing F or M.

    p_y and m_y=E[C_F-C_M|X,Y=y] are conditional on current cheap information X.
    Cost includes feature acquisition and the extra decision's inference CPU.
    This is a design/calibration operator. Empirical bins are not a deployed
    oracle. Optional epsilon_y are caller-supplied genuine mean-error bounds;
    this routine does not estimate or certify them.
    """
    p = _finite(probabilities, "probabilities")
    m = _finite(conditional_gains, "conditional_gains")
    cost = float(incremental_cost)
    if len(p) != len(m) or any(x < 0 for x in p) or not math.isfinite(cost) or cost < 0:
        raise ValueError("invalid probability/gain/cost contract")
    if not math.isclose(math.fsum(p), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("probabilities must sum to one")
    prior_mean = math.fsum(pi * mi for pi, mi in zip(p, m))
    after = math.fsum(pi * max(mi, 0.0) for pi, mi in zip(p, m))
    voi = after - max(prior_mean, 0.0)
    radius = None
    if mean_error_bounds is not None:
        eps = _finite(mean_error_bounds, "mean_error_bounds")
        if len(eps) != len(p) or any(x < 0 for x in eps):
            raise ValueError("invalid error bounds")
        radius = 2 * math.fsum(pi * ei for pi, ei in zip(p, eps))
    lower = voi if radius is None else voi - radius
    return {
        "prior_mean_gain": prior_mean,
        "conditional_oracle_value": voi,
        "paid_net_value": voi - cost,
        "mean_deviation_upper_bound": 0.5
        * math.fsum(pi * abs(mi - prior_mean) for pi, mi in zip(p, m)),
        "assumed_error_radius": radius,
        "decision_lower_value": lower,
        "buy": lower > cost,
        "evidence_scope": "forecast_only"
        if radius is None
        else "conditional_on_supplied_valid_error_bounds",
    }
