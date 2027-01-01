"""Typed Origin140 candidate evidence, never a posterior probability."""

from math import exp, isfinite
from statistics import mean
import hashlib, json


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


KINDS = (
    "matched_descriptive_cost",
    "runtime_reference_proxy",
    "natural_teacher_proxy",
    "weighted_teacher_proxy",
    "approx_gate_increment",
)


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
    p = dict(masses={"V": 100.0, "A50": 100.0}, credited={}, events=[])
    assert credit(p, "runtime_reference_proxy", "V", "B", {"gomoku": 0.3}, "x")
    v = p["masses"]["V"]
    assert 100 < v <= 100 * exp(0.5)
    assert not credit(p, "runtime_reference_proxy", "V", "B", {"gomoku": 0.3}, "x")
    try:
        credit(p, "runtime_reference_proxy", "V", "B", {"gomoku": 0.2}, "x")
    except AssertionError:
        pass
    else:
        raise AssertionError("conflict")
    assert credit(p, "natural_teacher_proxy", "A50", "B", {"ttt": -0.1}, "y")
    assert p["masses"]["A50"] < 100
    for k in ("arena_censored", "calibration", "alias"):
        try:
            credit(p, k, "V", "B", {"go": 1.0}, "z")
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    print(
        "PASS v10 signed bounded evidence, replay, conflict, censored/alias/calibration exclusion"
    )


if __name__ == "__main__":
    test()
