"""Fixed-panel internal Elo for two-seat WDL games.

Pass a JSON file containing game, protocol, candidate, anchors, rows and
optionally checkpoint and rolling. --campaign replays ordered frozen attempts.
One statistical unit comprises *all* seats and anchors at a common opening.
The units are relative Elo against this fixed opponent mixture. There is no
human-scale origin or promotion authority in this evaluator.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

ROLES = ("random", "initial", "incumbent")
SCHEMA = "quartz-panel-v1"
FIELDS = {"game", "protocol", "opening", "first", "second", "score_first"}
RISK = 1 / 20  # one declared campaign
# Up to two frozen candidates with a shared paired contrast per checkpoint.
CLAIMS = 2 * (len(ROLES) + 2) + 1


def _id(value):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("expected nonempty canonical identifier")
    return value


def _sha(value):
    if not re.fullmatch("[a-f0-9]{64}", _id(value)):
        raise ValueError("expected lowercase SHA-256")
    return value


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validate(game, protocol, candidate, anchors, checkpoint, rolling):
    if type(anchors) is not dict or set(anchors) != set(ROLES):
        raise ValueError("expected random, initial and incumbent identities")
    ids = [_id(anchors[r]) for r in ROLES]
    _id(game)
    _id(protocol)
    if len(set(ids)) != len(ids) or _id(candidate) in ids:
        raise ValueError(
            "need three distinct frozen opponents and a separate candidate"
        )
    if rolling is not None and _id(rolling) == candidate:
        raise ValueError("cannot evaluate against the same model")
    if type(checkpoint) is not int or not 1 <= checkpoint < 2**63:
        raise ValueError("positive checkpoint index required")


def _panel_id(game, protocol, anchors):
    return _digest(
        dict(game=game, protocol=protocol, anchors=anchors, schema=SCHEMA, scale=400)
    )


def _blocks(rows, *, game, protocol, candidate, anchors, checkpoint=1, rolling=None):
    _validate(game, protocol, candidate, anchors, checkpoint, rolling)
    opponents = set(anchors.values())
    if rolling is not None:
        opponents.add(rolling)
    blocks = {}
    for row in rows:
        if (
            type(row) is not dict
            or row.keys() != FIELDS
            or row["game"] != game
            or row["protocol"] != protocol
        ):
            raise ValueError("foreign game, protocol or row fields")
        first, second = _id(row["first"]), _id(row["second"])
        seat = int(first != candidate)
        opp = first if seat else second
        if opp not in opponents or (seat and second != candidate):
            raise ValueError("unexpected matchup")
        score = row["score_first"]
        if type(score) not in (int, float) or score not in (0, 0.5, 1):
            raise ValueError("need completed WDL scores")
        block = blocks.setdefault(_id(row["opening"]), {})
        if (opp, seat) in block:
            raise ValueError("duplicate opponent, opening and seat")
        block[opp, seat] = int(2 * (1 - score if seat else score))
    if not blocks or any(len(block) != 2 * len(opponents) for block in blocks.values()):
        raise ValueError("expected both seats for every opponent on every opening")
    return blocks


def _log_e(hist, den, q):
    """A5 bounded mixture on an integer lattice with denominator den."""
    terms = [(i, n) for i, n in enumerate(hist) if n]
    logs = []
    if not hist[0]:
        logs.append(
            math.fsum(n * math.log(i / (den * q)) for i, n in terms) - math.log(2)
        )
    ratios = [(i / (den * q) - 1, n) for i, n in terms]
    for j in range(1, 53):
        lam = 2.0 ** (-j)
        logs.append(
            math.fsum(n * math.log1p(lam * r) for r, n in ratios)
            - (j + 1) * math.log(2)
        )
    m = max(logs)
    return m + math.log(math.fsum(math.exp(s - m) for s in logs))


def _lower(hist, barrier):
    if hist[0] == sum(hist):
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(53):
        mid = (lo + hi) / 2
        if _log_e(hist, len(hist) - 1, mid) > barrier:
            lo = mid
        else:
            hi = mid
    return lo


def _interval(hist, checkpoint):
    risk = RISK / (CLAIMS * checkpoint * (checkpoint + 1))
    barrier = math.log(2 / risk)
    return _lower(hist, barrier), 1 - _lower(hist[::-1], barrier), risk


def _elo(p):
    return 400 * (math.log10(p) - math.log10(1 - p)) if 0 < p < 1 else None


def _units(block, opponents):
    return sum(block[opp, seat] for opp in opponents for seat in (0, 1))


def _summary(blocks, opponents, checkpoint):
    den = 4 * len(opponents)
    hist = [0] * (den + 1)
    tally = Counter()
    for block in blocks.values():
        hist[_units(block, opponents)] += 1
        tally.update(block[opp, seat] for opp in opponents for seat in (0, 1))
    n = len(blocks)
    games = 2 * n * len(opponents)
    score = (2 * tally[2] + tally[1]) / (2 * games)
    lo, hi, risk = _interval(hist, checkpoint)
    return dict(
        blocks=n,
        games=games,
        wins=tally[2],
        draws=tally[1],
        losses=tally[0],
        histogram=hist,
        score=score,
        lower_score=lo,
        upper_score=hi,
        elo=_elo(score),
        lower_elo=_elo(lo),
        upper_elo=_elo(hi),
        elo_boundary="negative" if score == 0 else "positive" if score == 1 else None,
        saturated=score in (0, 1),
        risk=risk,
    )


def rate_panel(rows, *, game, protocol, candidate, anchors, checkpoint=1, rolling=None):
    """Report a diagnostic at one checkpoint. Never issues a switch receipt."""
    blocks = _blocks(
        rows,
        game=game,
        protocol=protocol,
        candidate=candidate,
        anchors=anchors,
        checkpoint=checkpoint,
        rolling=rolling,
    )
    by_anchor = {r: _summary(blocks, [anchors[r]], checkpoint) for r in ROLES}
    extra = None
    if rolling is not None:
        alias = next((r for r in ROLES if anchors[r] == rolling), None)
        stats = by_anchor[alias] if alias else _summary(blocks, [rolling], checkpoint)
        extra = dict(stats, engine=rolling, alias=alias)
    return dict(
        schema=SCHEMA,
        game=game,
        protocol=protocol,
        candidate=candidate,
        panel_id=_panel_id(game, protocol, anchors),
        anchors=dict(anchors),
        checkpoint=checkpoint,
        panel=_summary(blocks, anchors.values(), checkpoint),
        by_anchor=by_anchor,
        rolling=extra,
        human_elo=None,
        human_1000=False,
        crossed=False,
        diagnostic=True,
    )


def compare_panels(left, right):
    """Paired score difference at one frozen checkpoint, left minus right."""
    x, y = _blocks(**left), _blocks(**right)
    if (
        any(left[k] != right[k] for k in ("game", "protocol", "anchors"))
        or x.keys() != y.keys()
    ):
        raise ValueError("cannot compare different scales or opening groups")
    checkpoint = left.get("checkpoint", 1)
    if left["candidate"] == right["candidate"] or checkpoint != right.get(
        "checkpoint", 1
    ):
        raise ValueError("distinct candidates at a common checkpoint required")
    fixed = left["anchors"].values()
    den = 4 * len(fixed)
    hist = [0] * (2 * den + 1)
    for opening, b in x.items():
        hist[den + _units(b, fixed) - _units(y[opening], fixed)] += 1
    lo, hi, risk = _interval(hist, checkpoint)
    delta = sum((i - den) * n for i, n in enumerate(hist)) / (den * len(x))
    return dict(
        left=left["candidate"],
        right=right["candidate"],
        panel_id=_panel_id(left["game"], left["protocol"], left["anchors"]),
        checkpoint=checkpoint,
        blocks=len(x),
        histogram=hist,
        score_delta=delta,
        lower_delta=2 * lo - 1,
        upper_delta=2 * hi - 1,
        risk=risk,
        diagnostic=True,
    )


def registration(
    *,
    game,
    protocol,
    candidate,
    anchors,
    checkpoint,
    openings,
    rolling=None,
    previous=None,
):
    """Persist this digest independently before observing any candidate result."""
    _validate(game, protocol, candidate, anchors, checkpoint, rolling)
    for key in [protocol, candidate, *anchors.values()]:
        _sha(key)
    if rolling is not None:
        _sha(rolling)
    if (previous is None) != (checkpoint == 1):
        raise ValueError("need exactly the preceding receipt except at checkpoint one")
    if previous is not None:
        _sha(previous)
    if (
        type(openings) is not list
        or not openings
        or len({_sha(o) for o in openings}) != len(openings)
    ):
        raise ValueError("need unique opening hashes in scheduled order")
    return _digest(
        dict(
            panel_id=_panel_id(game, protocol, anchors),
            candidate=candidate,
            checkpoint=checkpoint,
            openings=openings,
            rolling=rolling,
            previous=previous,
            claims=CLAIMS,
            risk=RISK,
        )
    )


def campaign(attempts, *, game, protocol, anchors):
    """Replay registered prefixes, including void slots. Verify receipts externally."""
    seen = set()
    reports = []
    previous = None
    for k, slot in enumerate(attempts, 1):
        fields = {"candidate", "checkpoint", "rows", "openings"}
        if (
            type(slot) is not dict
            or set(slot) not in (fields, fields | {"rolling"})
            or slot["checkpoint"] != k
        ):
            raise ValueError("expected consecutive registered attempts")
        candidate = slot["candidate"]
        openings = slot["openings"]
        rows = slot["rows"]
        kwargs = dict(
            game=game,
            protocol=protocol,
            candidate=candidate,
            anchors=anchors,
            checkpoint=slot["checkpoint"],
            rolling=slot.get("rolling"),
        )
        stamp = registration(**kwargs, openings=openings, previous=previous)
        if seen.intersection(openings):
            raise ValueError("reused opening across attempts")
        seen.update(openings)
        previous = _digest(dict(registration=stamp, rows=rows))
        if rows is None:
            report = dict(checkpoint=k, candidate=candidate, crossed=False)
        else:
            if type(rows) is not list:
                raise ValueError("expected a list of rows or null for a void attempt")
            report = rate_panel(rows, **kwargs)
            n = report["panel"]["blocks"]
            if {g["opening"] for g in rows} != set(openings[:n]):
                raise ValueError("expected a complete registered prefix")
        reports.append(
            dict(report, registration=stamp, receipt=previous, void=rows is None)
        )
    if not reports:
        raise ValueError("empty campaign")
    return dict(
        schema=SCHEMA,
        game=game,
        protocol=protocol,
        anchors=dict(anchors),
        panel_id=_panel_id(game, protocol, anchors),
        attempts=reports,
        campaign_risk=RISK,
        receipt=previous,
        crossed=False,
        human_1000=False,
    )


def _strict(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--campaign", action="store_true")
    args = parser.parse_args()
    try:
        data = json.loads(
            args.ledger.read_text(encoding="utf-8"), object_pairs_hook=_strict
        )
        result = (campaign if args.campaign else rate_panel)(**data)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
