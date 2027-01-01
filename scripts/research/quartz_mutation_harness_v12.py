"""Typed signed proposal mass, not posterior or significance."""

from math import exp, isfinite
from statistics import mean
import hashlib, json

KINDS = (
    "matched_packed_cost",
    "block_value_proxy",
    "frozen_native_stop",
    "equal_debit_teacher",
    "weighted_cheap_teacher",
    "historical_anchor_pilot",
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
    p = dict(masses={"H": 100.0, "D": 100.0}, events=[], credited={})
    assert credit(p, "matched_packed_cost", "H", "N", {"hex": 0.2}, "x")
    assert not credit(p, "matched_packed_cost", "H", "N", {"hex": 0.2}, "x")
    assert credit(p, "equal_debit_teacher", "D", "K", {"go": -0.1}, "y")
    for k in ("alias", "censored", "calibration", "diagnostic", "historical_replay"):
        try:
            credit(p, k, "H", "N", {"x": 1.0}, "z")
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    print("PASS typed signed v12 and duplicate/exclusion")


if __name__ == "__main__":
    test()
