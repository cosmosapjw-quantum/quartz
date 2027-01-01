"""Prequential internal Elo for frozen, direct, paired comparisons.

A row is a complete two-seat result from the first seat's perspective. Use
rate() for exploration only. For confirmation replay the entire sequence of
registered attempts with campaign(). Keep this ledger outside training data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

TARGET = 1000
TARGET_SCORE = 1 / (1 + 10 ** (-TARGET / 400))
# Overall false-claim risk for ONE declared game/anchor/protocol trajectory.
RISK = 1 / 20
FIELDS = {"game", "protocol", "opening", "first", "second", "score_first"}


def _id(s):
    if type(s) is not str or not s or s.strip() != s:
        raise ValueError("expected a nonempty canonical identifier")
    return s


def _sha(s):
    if not re.fullmatch("[0-9a-f]{64}", _id(s)):
        raise ValueError("expected a SHA256 identity")
    return s


def _elo(rate):
    if rate <= 0 or rate >= 1:
        return None
    return 400 * (math.log10(rate) - math.log10(1 - rate))


def _tally(rows, game, protocol, anchor, candidate):
    for name in (game, protocol, anchor, candidate):
        _id(name)
    if candidate == anchor:
        raise ValueError("same engine on both sides does not measure progress")
    groups = {}
    for row in rows:
        if type(row) is not dict or row.keys() != FIELDS:
            raise ValueError("expected exactly the completed-game fields")
        if row["game"] != game or row["protocol"] != protocol:
            raise ValueError("mixed game or protocol")
        first, second = _id(row["first"]), _id(row["second"])
        if {first, second} != {anchor, candidate}:
            raise ValueError("need direct frozen candidate and gen_0 comparisons")
        score = row["score_first"]
        if type(score) not in (int, float) or score not in (0, 0.5, 1):
            raise ValueError("unresolved or invalid WDL")
        group = groups.setdefault(_id(row["opening"]), {})
        if first in group:
            raise ValueError("duplicate opening and seat")
        group[first] = score if first == candidate else 1 - score
    if not groups or any(len(group) != 2 for group in groups.values()):
        raise ValueError("missing color-swapped pair")
    # Quarter units are exact for two games, also in the presence of draws.
    return Counter(int(2 * sum(s.values())) for s in groups.values()), groups.keys()


def _log_e(counts, p):
    """Log mixture evidence for H0: conditional mean of each pair <= p."""
    if not 0 < p <= 1:
        raise ValueError("probability outside (0,1]")
    ratios = [(i / (4 * p) - 1, n) for i, n in counts.items()]
    if counts.get(0, 0) == 0:
        values = [
            math.fsum(n * math.log(i / (4 * p)) for i, n in counts.items())
            - math.log(2)
        ]
    else:
        values = []
    # Geometric stakes down to binary64 precision. Omitted nonnegative
    # mixture terms can only make detection more conservative.
    for j in range(1, 53):
        stake = 2.0 ** (-j)
        values.append(
            math.fsum(n * math.log1p(stake * x) for x, n in ratios)
            - (j + 1) * math.log(2)
        )
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(v - peak) for v in values))


def _lower(counts, barrier):
    if counts.get(0) == sum(counts.values()):
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(53):
        mid = (lo + hi) / 2
        if _log_e(counts, mid) > barrier:
            lo = mid
        else:
            hi = mid
    return lo


def _estimate(counts, checkpoint):
    if type(checkpoint) is not int or checkpoint < 1:
        raise ValueError("checkpoint index starts at one")
    n = sum(counts.values())
    score = sum(i * k for i, k in counts.items()) / (4 * n)
    risk = RISK / (checkpoint * (checkpoint + 1))
    barrier = math.log(2 / risk)
    lo = _lower(counts, barrier)
    hi = 1 - _lower({4 - i: k for i, k in counts.items()}, barrier)
    return dict(
        checkpoint=checkpoint,
        pairs=n,
        score=score,
        elo=_elo(score),
        elo_boundary="negative" if score == 0 else "positive" if score == 1 else None,
        histogram=[counts.get(i, 0) for i in range(5)],
        risk=risk,
        lower_score=lo,
        upper_score=hi,
        lower_elo=_elo(lo),
        upper_elo=_elo(hi),
        threshold_score=TARGET_SCORE,
        target=TARGET,
        crossed=False,
    )


def rate(rows, *, game, protocol, anchor, candidate, checkpoint=1, confirm=False):
    """Descriptive evaluation. Intervals require the sampling law in ELO.md."""
    if confirm is not False:
        raise ValueError("confirm using the complete campaign only")
    counts, _ = _tally(rows, game, protocol, anchor, candidate)
    return dict(
        game=game,
        protocol=protocol,
        anchor=anchor,
        candidate=candidate,
        diagnostic=True,
        **_estimate(counts, checkpoint),
    )


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def registration(
    *, game, protocol, anchor, checkpoint, candidate, openings, previous=None
):
    """Record this before exposing the frozen candidate to a fresh evaluation.

    Use the preceding attempt receipt as previous. Identical inputs return the
    same commitment across machines. Store it outside the writable run ledger.
    """
    return _digest(
        dict(
            schema="quartz-a5-internal-elo",
            game=game,
            protocol=protocol,
            anchor=anchor,
            checkpoint=checkpoint,
            candidate=candidate,
            openings=openings,
            previous=previous,
            target=TARGET,
            scale=400,
            risk=RISK,
        )
    )


def _strict_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def campaign(attempts, *, game, protocol, anchor):
    """Replay *all* attempts in registration order, including invalid ones.

    Each opening is the hash of its canonical held-out opening group.
    Each candidate is an immutable Quartz engine identity. The protocol binds
    sampling, adjudication, time budget, rule version and training exclusion.
    A void pair invalidates its whole attempt. Retain that slot as rows=None.
    External receipts must attest completeness, randomization and exclusion.
    """
    _id(game)
    _sha(protocol)
    _sha(anchor)
    seen = set()
    reports = []
    previous = None
    for k, item in enumerate(attempts, 1):
        if (
            set(item) != {"checkpoint", "candidate", "openings", "rows"}
            or type(item["checkpoint"]) is not int
            or item["checkpoint"] != k
        ):
            raise ValueError("expected consecutive registrations with no omitted slots")
        candidate = _sha(item["candidate"])
        if candidate == anchor:
            raise ValueError("self-comparison")
        openings = item["openings"]
        if type(openings) is not list or not openings:
            raise ValueError("expected registered opening hashes")
        for h in openings:
            if _sha(h) in seen:
                raise ValueError("reused opening across attempts")
            seen.add(h)
        commitment = registration(
            game=game,
            protocol=protocol,
            anchor=anchor,
            checkpoint=k,
            candidate=candidate,
            openings=openings,
            previous=previous,
        )
        rows = item["rows"]
        if rows is not None and type(rows) is not list:
            raise ValueError("expected a list of completed records")
        previous = _digest(dict(registration=commitment, rows=rows))
        if rows is None:
            reports.append(
                dict(
                    candidate=candidate,
                    checkpoint=k,
                    crossed=False,
                    void=True,
                    registration=commitment,
                    receipt=previous,
                )
            )
            continue
        counts, keys = _tally(rows, game, protocol, anchor, candidate)
        # Permit sequential looks only at a complete registered prefix.
        if keys != set(openings[: len(keys)]):
            raise ValueError("reordered sample selection or missing registered opening")
        result = _estimate(counts, k)
        result.update(
            candidate=candidate,
            void=False,
            registration=commitment,
            receipt=previous,
            crossed=result["lower_score"] > TARGET_SCORE,
        )
        reports.append(result)
    if not reports:
        raise ValueError("no registered attempt")
    first = next((r for r in reports if r["crossed"]), None)
    return dict(
        game=game,
        protocol=protocol,
        anchor=anchor,
        attempts=reports,
        campaign_risk=RISK,
        first_crossing=first,
        receipt=previous,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--campaign", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.ledger.read_text(), object_pairs_hook=_strict_object)
    report = (campaign if args.campaign else rate)(**data)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
