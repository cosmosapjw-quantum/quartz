"""Origin138: domain-balanced proposal credit. Scores are not probabilities."""

from math import exp, isfinite
from statistics import mean
import hashlib, json


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def credit(p, kind, arm, reference, blocks, source, scale):
    assert kind in ("game_macro_root", "game_macro_memory", "specialized_root")
    assert arm in p["masses"] and blocks and scale > 0
    assert all(isinstance(k, str) and isfinite(v) for k, v in blocks.items())
    event = dict(
        kind=kind,
        arm=arm,
        reference=reference,
        blocks=blocks,
        source=source,
        scale=scale,
    )
    key = digest([kind, arm, reference, source])
    if key in p["credited"]:
        assert p["credited"][key] == digest(event), "conflicting replay"
        return False
    # Each call aggregates equally weighted predeclared game groups (or X1 opening families).
    # Group size does not increase its authority.
    n = len(blocks)
    signal = mean(blocks.values())
    gain = max(-0.5, min(0.5, n / (n + 8) * signal / scale))
    before = p["masses"][arm]
    after = before * exp(gain)
    p["masses"][arm] = after
    p["credited"][key] = digest(event)
    p["events"].append(
        dict(
            event,
            key=key,
            n=n,
            signal=signal,
            log_gain=gain,
            before=before,
            after=after,
        )
    )
    return True


def _test():
    p = dict(masses={"M": 100.0}, credited={}, events=[])
    assert credit(
        p, "game_macro_root", "M", "B", {"go": -0.01, "chess": 0.03}, "abc", 0.04
    )
    a = p["masses"]["M"]
    assert a > 100
    assert not credit(
        p, "game_macro_root", "M", "B", {"go": -0.01, "chess": 0.03}, "abc", 0.04
    )
    assert p["masses"]["M"] == a
    try:
        credit(
            p, "game_macro_root", "M", "B", {"go": -0.02, "chess": 0.03}, "abc", 0.04
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("conflict")
    try:
        credit(p, "arena_censored", "M", "B", {"go": 0.5}, "c", 0.04)
    except AssertionError:
        pass
    else:
        raise AssertionError("censored strength credit")
    assert credit(
        p, "game_macro_memory", "M", "T", {"go": 0.0, "chess": -0.1}, "xyz", 0.04
    )
    assert p["masses"]["M"] < a
    print("PASS v8: sign, bounded update, replay, conflict, censored exclusion")


if __name__ == "__main__":
    _test()
