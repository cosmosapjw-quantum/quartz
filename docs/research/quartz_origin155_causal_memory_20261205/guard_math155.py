"""Exact-real finite-mask CE excess formula, evaluated in ordinary float64.

A diagnostic reserve: this does not alter the frozen actual training loss or
replace the post-serialization sentinel and observed-loss gates.
"""

import math


def mask_ce_excess(legal_logits, illegal_count, target_mass, sentinel=-1e9):
    z = list(legal_logits)
    if not z or any(not math.isfinite(x) for x in z):
        raise ValueError("finite nonempty legal support required")
    if type(illegal_count) is not int or illegal_count < 0:
        raise ValueError("nonnegative illegal count required")
    if not math.isfinite(target_mass) or target_mass < 0 or not math.isfinite(sentinel):
        raise ValueError("invalid mass or sentinel")
    if illegal_count == 0 or target_mass == 0:
        return 0.0
    maximum = max(z)
    # Subtract before adding logsumexp to retain near-sentinel resolution.
    t = (
        math.log(illegal_count)
        + (sentinel - maximum)
        - math.log(math.fsum(math.exp(x - maximum) for x in z))
    )
    if not math.isfinite(t):
        raise ArithmeticError("nonfinite mask ratio")
    softplus = t + math.log1p(math.exp(-t)) if t > 0 else math.log1p(math.exp(t))
    value = target_mass * softplus
    if not math.isfinite(value):
        raise ArithmeticError("nonfinite CE excess")
    return value
