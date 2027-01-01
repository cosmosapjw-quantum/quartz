"""Scoped proposal-mass updates from signed, typed, nonduplicated evidence."""

from math import exp, isfinite
from statistics import mean
import hashlib, json

KINDS = (
    "observer_cost",
    "lazy_capture_cost",
    "token_cost",
    "ordinary_states",
    "exact_state_selection",
    "same_state_exact_value",
    "same_state_exact_policy",
    "soft_support",
    "value_only_aux",
    "protected_step",
    "stable_root",
    "strict_trust",
    "relaxed_trust",
    "adam_aux",
    "equal_call_feedback",
    "switching_feedback",
    "active_calibrated_control",
    "compact_capture_cost",
    "adam_raw_aux",
    "adam_exact_label",
    "inner_grid",
    "inner_one_shot",
    "soft_half",
    "inner_cost_efficiency",
    "borrowed_receipt_cost",
    "duplicate_export_cost",
    "historical_gate",
    "paired_regret_guard",
    "learner_cost_only",
    "exact_prior_decision",
    "lean_export",
    "historical_net_proxy",
    "direct_gradient",
    "entropy_tilt",
    "direct_combined",
    "resource_purchase_net",
)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def credit(p, kind, arm, reference, blocks, source, scale=0.15):
    assert kind in KINDS and arm in p["masses"] and blocks and scale > 0
    assert all(isinstance(k, str) and isfinite(v) for k, v in blocks.items())
    e = dict(
        kind=kind,
        arm=arm,
        reference=reference,
        blocks=blocks,
        source=source,
        scale=scale,
    )
    k = digest([kind, arm, reference, source])
    if k in p["credited"]:
        assert p["credited"][k] == digest(e), "conflicting receipt"
        return False
    n = len(blocks)
    z = mean(blocks.values())
    g = max(-0.5, min(0.5, n / (n + 8) * z / scale))
    before = p["masses"][arm]
    after = before * exp(g)
    p["masses"][arm] = after
    p["credited"][k] = digest(e)
    p["events"].append(
        dict(e, key=k, n=n, signal=z, log_gain=g, before=before, after=after)
    )
    return True


def test():
    p = dict(masses={"O": 100.0, "X": 100.0}, events=[], credited={})
    assert credit(p, "observer_cost", "O", "M0", {"hex": -0.2}, "x")
    assert not credit(p, "observer_cost", "O", "M0", {"hex": -0.2}, "x")
    try:
        credit(p, "observer_cost", "O", "M0", {"hex": 0.1}, "x")
    except AssertionError:
        pass
    else:
        raise AssertionError("conflict")
    assert credit(p, "same_state_exact_value", "X", "I", {"ttt": 0.01}, "y")
    assert p["masses"]["O"] < 100 < p["masses"]["X"]
    for k in (
        "flat_reference",
        "alias",
        "censored",
        "calibration",
        "diagnostic",
        "historical_replay",
    ):
        try:
            credit(p, k, "X", "I", {"x": 1.0}, "z")
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    print("PASS v20 typed signed credit, duplicate/conflict and exclusions")


if __name__ == "__main__":
    test()
