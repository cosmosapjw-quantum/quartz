"""Typed single-trace learning and decision-risk research credit.
Proposal masses are exploration weights, not posterior probabilities."""

from math import exp, isfinite
from statistics import mean
import hashlib, json

KINDS = (
    "same_trace_cost",
    "single_trace_learning",
    "time_target_learning",
    "equal_call_block",
    "risk_proxy_violation",
    "risk_proxy_informative",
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
    p = dict(masses={"O": 100.0, "V": 100.0}, events=[], credited={})
    assert credit(p, "same_trace_cost", "O", "S", {"hex": 0.2}, "x")
    assert not credit(p, "same_trace_cost", "O", "S", {"hex": 0.2}, "x")
    try:
        credit(p, "same_trace_cost", "O", "S", {"hex": 0.1}, "x")
    except AssertionError:
        pass
    else:
        raise AssertionError("conflict")
    assert credit(p, "risk_proxy_violation", "V", "B", {"go": -0.2}, "y")
    assert p["masses"]["V"] < 100
    for k in (
        "flat_reference",
        "alias",
        "censored",
        "calibration",
        "diagnostic",
        "historical_replay",
    ):
        try:
            credit(p, k, "V", "B", {"x": 1.0}, "z")
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    print(
        "PASS v13 typed signed evidence, conflict, alias and flat-reference exclusion"
    )


if __name__ == "__main__":
    test()
