"""Resume without mutating the first recorded timing or treating elapsed time as state."""

import math
from .a6_cycle import put
from .a7_study import read
from .dev_replay import require, encode


def semantics(data):
    fit = dict(data["fit"])
    for k in ("time", "train_seconds", "eval_seconds"):
        x = fit.pop(k)
        require(
            type(x) in (int, float) and math.isfinite(x) and x >= 0,
            "invalid elapsed time",
        )
    return encode(dict(data, fit=fit))


def publish(path, data):
    if path.name == "summary.json":
        normalized = semantics(data)
        if path.exists():
            prior = read(path)
            require(semantics(prior) == normalized, "non-timing drift")
            # Verify the prior serialization; never replace it on recovery.
            return put(path, prior)
    put(path, data)
