"""Origin139: typed cost, routing and neural generalization credit.
Proposal masses, not posterior probabilities. Only new heldout evidence.
"""

from math import exp, isfinite
from statistics import mean
import hashlib, json


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def credit(p, kind, arm, reference, blocks, source, scale):
    assert kind in (
        "semantic_paired_cost",
        "frozen_routing_cost",
        "changed_teacher_proxy",
    )
    assert arm in p["masses"] and blocks and scale > 0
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
        assert p["credited"][k] == digest(e), "conflicting evidence"
        return False
    n = len(blocks)
    signal = mean(blocks.values())
    gain = max(-0.5, min(0.5, n / (n + 8) * signal / scale))
    before = p["masses"][arm]
    after = before * exp(gain)
    p["masses"][arm] = after
    p["credited"][k] = digest(e)
    p["events"].append(
        dict(e, key=k, n=n, signal=signal, log_gain=gain, before=before, after=after)
    )
    return True


def test():
    p = dict(masses={"F": 100.0, "Distill": 100.0}, credited={}, events=[])
    assert credit(
        p, "semantic_paired_cost", "F", "S", {"chess": 0.2, "go": 0.1}, "a", 0.15
    )
    assert p["masses"]["F"] > 100
    assert not credit(
        p, "semantic_paired_cost", "F", "S", {"chess": 0.2, "go": 0.1}, "a", 0.15
    )
    try:
        credit(
            p, "semantic_paired_cost", "F", "S", {"chess": 0.3, "go": 0.1}, "a", 0.15
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("conflict")
    assert credit(p, "changed_teacher_proxy", "Distill", "B", {"ttt": -0.2}, "b", 0.15)
    assert p["masses"]["Distill"] < 100
    for k in ("arena_censored", "calibration", "alias"):
        try:
            credit(p, k, "F", "B", {"go": 1.0}, "c", 0.15)
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    print(
        "PASS v9 signed typed updates, cap, replay, conflict, censored/alias exclusion"
    )


if __name__ == "__main__":
    test()
