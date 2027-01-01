"""Shadow only. No search over multipliers, windows, lanes or validation scores."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from statistics import mean

BUDGET_NS = 8_000_000
RESERVE_NS = 1_250_000
M02_SHA = "4afb9e249ea806c39b41f4fec6fed08d1a2e6e409ad563accedea3af9d64a8a1"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def check(row):
    if len(row) != 8 or any(type(x) is not int or x <= 0 for x in row):
        raise ValueError("require eight observed, positive integer ns costs")


def innovation(row):
    check(row)
    return max(0, max(b - a for a, b in zip(row, row[1:])))


def calibrate(rows):
    scores = sorted(innovation(row) for row in rows)
    k = (19 * (len(scores) + 1) + 19) // 20
    return scores[k - 1] if k <= len(scores) else math.inf


def allow_optional(remaining_ns, previous_ns, margin_ns):
    """Never call for the mandatory root. No information about the next block."""
    if (
        type(remaining_ns) is not int
        or type(previous_ns) is not int
        or previous_ns <= 0
        or type(margin_ns) is not int
        or margin_ns < 0
    ):
        return False
    return remaining_ns >= RESERVE_NS + previous_ns + margin_ns


def prefix(row, margin):
    """Fixed-trace counterfactual. Charge block costs only, ignore IPC and setup."""
    check(row)
    elapsed = row[0]
    for j in range(1, 8):
        if not allow_optional(BUDGET_NS - elapsed, row[j - 1], margin):
            return j
        elapsed += row[j]
    return 8


def evaluate(rows, margin):
    if not rows or type(margin) is not int or margin < 0:
        raise ValueError("no complete evaluation rows or finite calibration")
    losses, kept, avoidable, over, covered = [], [], [], [], []
    for row in rows:
        covered.append(innovation(row) <= margin)
        for a, b in zip(row, row[1:]):
            error = b - (a + margin)
            losses.append(max(19 * error, -error) / 20)
        n = prefix(row, margin)
        kept.append(n - 1)
        feasible = max((j for j in range(9) if sum(row[:j]) + RESERVE_NS <= BUDGET_NS))
        avoidable.append(max(0, feasible - n))
        over.append(n > feasible)
    return dict(
        requests=len(rows),
        covered=sum(covered),
        pinball95_ns=mean(losses),
        optional_blocks_kept=sum(kept),
        feasible_blocks_forgone=sum(avoidable),
        over_budget_prefixes=sum(over),
        mandatory_alone_over=sum(r[0] + RESERVE_NS > BUDGET_NS for r in rows),
    )


def compare(rows, margin):
    return dict(rank=evaluate(rows, margin), previous=evaluate(rows, 0))


def historical(path):
    import numpy as np

    if digest(path) != M02_SHA:
        raise ValueError("unrecognized M02 archive")
    with np.load(path, allow_pickle=False) as data:
        costs = data["block_us"]
        if (
            costs.shape != (72, 8)
            or data["censored"].shape != costs.shape
            or data["censored"].any()
            or not np.isfinite(costs).all()
            or data["partition"].tolist()
            != ["train", "train", "val", "test"] * 9
            + ["val_gen2", "val_gen2", "test_gen2", "test_gen2"] * 9
        ):
            raise ValueError("unexpected split, censored or nonfinite M02 record")
        rows = np.rint(1000 * costs).astype(np.int64).tolist()
    # All historical Combo171 partitions are development data here.
    margin = calibrate(rows[:36])
    return dict(
        input_sha256=M02_SHA,
        calibration="M02_a6 Combo171 all 36 dev rows",
        margin_ns=margin,
        historical_gen2=compare(rows[36:], margin),
    )
