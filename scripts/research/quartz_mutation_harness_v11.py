"""Typed, bounded proposal weights; not probabilities or significance tests."""

from math import exp, isfinite
from statistics import mean
import hashlib, json


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


KINDS = (
    "matched_event_cost",
    "runtime_value_proxy",
    "allocation_value_proxy",
    "natural_teacher_proxy",
    "weighted_teacher_proxy",
    "head_ablation_proxy",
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
    p = dict(masses={"V": 100.0, "D": 100.0}, events=[], credited={})
    assert credit(p, "runtime_value_proxy", "V", "B", {"gomoku": 0.4}, "a")
    assert 100 < p["masses"]["V"] <= 100 * exp(0.5)
    assert not credit(p, "runtime_value_proxy", "V", "B", {"gomoku": 0.4}, "a")
    try:
        credit(p, "runtime_value_proxy", "V", "B", {"gomoku": 0.5}, "a")
    except AssertionError:
        pass
    else:
        raise AssertionError("conflict")
    assert credit(p, "natural_teacher_proxy", "D", "B", {"hex5": -0.1}, "b")
    assert p["masses"]["D"] < 100
    for k in ("calibration", "alias", "censored", "post_selection_diagnostic"):
        try:
            credit(p, k, "V", "B", {"gomoku": 1.0}, "c")
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    print(
        "PASS v11 bounded signed typed credit and duplicate/conflict/exclusion checks"
    )


if __name__ == "__main__":
    test()
