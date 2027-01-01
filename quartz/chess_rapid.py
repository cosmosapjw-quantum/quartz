"""Offline chess adapter for the predeclared Lichess rapid 1000 cohort.

No network access. The independent custodian must attest eligibility, actual
play, event outcomes (including resignation), sampling and wall clocks. Digests
bind the submitted data, they cannot supply that trust.
"""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re

from . import panel_elo as pe, target_pool as tp
from .target_pool import check


SCHEMA = "quartz-chess-rapid-v1"
TARGET = dict(
    game="chess",
    pool="lichess/rapid",
    target=1000,
    rules="offline-standard-8ply-v1",
    clock="600+0",
)
_TAG = re.compile(r'\[([A-Za-z]+) "([^"\n]*)"\]')
_CLOCK = re.compile(r"\{\[%clk 0:(\d\d):([0-5]\d)(?:\.(\d{1,3}))?\]\}")
_SCORE = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}


def opening_id(moves):
    """Match tools.v13.a6_cycle (dev_replay.fingerprint, including spaces)."""
    return hashlib.sha256(
        json.dumps(moves, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _date(s):
    check(
        type(s) is str and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s),
        "expected ISO calendar date",
    )
    return date.fromisoformat(s)


def _unit(unit):
    from .dead import Board

    check(
        type(unit) is dict
        and set(unit)
        == {
            "moves",
            "opponent",
            "attestation",
            "consent",
            "rating",
            "established",
            "human",
        }
        and unit["consent"] is True,
        "enrollment",
    )
    pe._sha(unit["attestation"])
    moves = unit["moves"]
    check(type(moves) is list and len(moves) == 8, "expected eight-ply opening")
    board = Board()
    for token in moves:
        check(
            type(token) is str
            and token in {m.uci() for m in board.legal_moves}
            and not board.is_game_over(),
            "illegal opening",
        )
        board.push_uci(token)
    check(not board.is_game_over(), "terminal opening")
    return dict(
        opponent=unit["opponent"],
        opening=opening_id(moves),
        rating=unit["rating"],
        human=unit["human"],
        established=unit["established"],
    )


def _game(pgn, seat, candidate, unit, spec, k, period):
    """Require a single standard game in the documented canonical PGN subset."""
    from .dead import Board

    check(type(pgn) is str and "\r" not in pgn, "expected PGN string with LF")
    header, body = pgn.strip().split("\n\n", 1)
    entries = []
    for line in header.splitlines():
        m = _TAG.fullmatch(line)
        check(m, "PGN tag")
        entries.append(m.groups())
    tags = pe._strict(entries)
    check(
        set(tags)
        == {
            "White",
            "Black",
            "Site",
            "Event",
            "Date",
            "TimeControl",
            "Result",
            "Termination",
            "Round",
        },
        "PGN tags",
    )
    day = _date(tags["Date"].replace(".", "-"))
    check(
        period[0] <= day <= period[1]
        and tags["Date"] == day.isoformat().replace("-", "."),
        "event date",
    )
    players = (candidate, unit["opponent"])
    check(
        (tags["White"], tags["Black"]) == players[::seat]
        and tags["Site"] == "Offline"
        and tags["Event"] == "Quartz rapid"
        and tags["TimeControl"] == spec["clock"]
        and tags["Round"] == str(k),
        "wrong game or seat",
    )
    result = tags["Result"]
    check(
        result in _SCORE and tags["Termination"] in ("normal", "time forfeit"),
        "unfinished game",
    )
    # Split clock comments as one token. Every other token must be consumed as
    # a move number, exact SAN or the final result. Reject null moves and RAV.
    words = re.findall(r"\{[^{}]*\}|[^\s]+", body)
    check(words and words.pop() == result, "missing or mismatched result")
    board = Board()
    clocks = {True: 600000, False: 600000}
    i = 0
    while i < len(words):
        check(not board.is_game_over(), "continued after terminal")
        if board.turn:
            check(words[i] == f"{board.fullmove_number}.", "move number")
            i += 1
        check(i < len(words), "missing move")
        move = board.parse_san(words[i])
        check(
            move in board.legal_moves and board.san(move) == words[i],
            "not canonical SAN",
        )
        i += 1
        if board.ply() < 8:
            check(move.uci() == unit["moves"][board.ply()], "opening mismatch")
        else:
            clock = _CLOCK.fullmatch(words[i]) if i < len(words) else None
            check(clock, "missing clock")
            mm, ss, frac = clock.groups()
            left = 60000 * int(mm) + 1000 * int(ss) + int((frac or "").ljust(3, "0"))
            check(0 < left <= clocks[board.turn], "invalid clock")
            clocks[board.turn] = left
            i += 1
        board.push(move)
    check(board.ply() >= 8, "truncated opening")
    end = board.outcome(claim_draw=False)
    if end:
        check(
            tags["Termination"] == "normal" and end.result() == result,
            "terminal result",
        )
    elif tags["Termination"] == "time forfeit":
        expected = (
            "1/2-1/2"
            if board.has_insufficient_material(not board.turn)
            else ("0-1" if board.turn else "1-0")
        )
        check(result == expected, "flag outcome")
    elif result != "1/2-1/2":
        check(
            not board.has_insufficient_material(result == "1-0"),
            "resignation without mating material",
        )
    score = _SCORE[result]
    return dict(
        seat=seat,
        opponent=unit["opponent"],
        opening=opening_id(unit["moves"]),
        score=score if seat == 1 else 1 - score,
        record=hashlib.sha256(pgn.encode()).hexdigest(),
        candidate=candidate,
        spec=pe._digest(spec),
    )


def _replay(campaign):
    check(
        type(campaign) is dict and set(campaign) == {"spec", "attempts", "exclusions"},
        "campaign",
    )
    spec = campaign["spec"]
    check(
        type(spec) is dict
        and set(spec) == set(TARGET) | {"sampling", "period"}
        and all(spec[k] == v for k, v in TARGET.items()),
        "wrong rapid pool",
    )
    pe._id(spec["sampling"])
    period = list(map(_date, pe._id(spec["period"]).split("/")))
    check(len(period) == 2 and period[0] <= period[1], "period")
    exclusions = campaign["exclusions"]
    check(
        type(exclusions) is list
        and len({pe._sha(i) for i in exclusions}) == len(exclusions),
        "invalid exclusions",
    )
    attempts = campaign["attempts"]
    check(type(attempts) is list and attempts, "empty campaign")
    raw, seals, audited = [], [], []
    attestations = set()
    previous = prior = None
    for k, run in enumerate(attempts, 1):
        check(
            type(run) is dict
            and set(run) == {"roster", "candidate", "results"}
            and type(run["roster"]) is list,
            "attempt",
        )
        candidate = pe._sha(run["candidate"])
        roster = [_unit(u) for u in run["roster"]]
        for u in run["roster"]:
            check(u["attestation"] not in attestations, "reused attestation")
            attestations.add(u["attestation"])
        reg = tp.registration(spec, roster, candidate, k, previous)
        bound = pe._digest([SCHEMA, reg, run["roster"], exclusions, prior])
        games = run["results"]
        pairs = None
        if games is not None:
            check(
                type(games) is list and len(games) == len(roster), "missing participant"
            )
            pairs = []
            for u, pair in zip(run["roster"], games, strict=True):
                check(type(pair) is list and len(pair) == 2, "missing PGN pair")
                pairs.append(
                    [
                        _game(s, seat, candidate, u, spec, k, period)
                        for s, seat in zip(pair, (1, -1), strict=True)
                    ]
                )
        previous = pe._digest([reg, pairs])
        prior = pe._digest([SCHEMA, bound, previous])
        raw.append(dict(registration=reg, receipt=previous))
        seals.append(dict(registration=bound, receipt=prior))
        audited.append(dict(candidate=candidate, roster=roster, results=pairs))
    report = tp.audit(spec, audited, raw, exclusions)
    return seals, report


def stamps(campaign):
    """Compute tags for independent custody. This function makes no claim."""
    return _replay(campaign)[0]


def audit(campaign, witness, *, candidate, spec, receipt, excluded=()):
    """Require independent pins, a nonvoid latest attempt and no removed exclusions."""
    seals, report = _replay(campaign)
    check(
        type(witness) is list
        and seals == witness
        and seals[-1]["receipt"] == pe._sha(receipt),
        "unwitnessed history",
    )
    check(pe._digest(report["spec"]) == pe._sha(spec), "spec mismatch")
    check(
        campaign["attempts"][-1]["candidate"] == pe._sha(candidate),
        "wrong latest candidate",
    )
    check(
        isinstance(excluded, (list, tuple, set))
        and {pe._sha(x) for x in excluded} <= set(campaign["exclusions"]),
        "missing exposure",
    )
    x = report["reports"][-1]
    check(not x["void"], "latest attempt void")

    def index(p):
        delta = pe._elo(p)
        return None if delta is None else TARGET["target"] + delta

    return dict(
        schema=SCHEMA,
        spec=report["spec"],
        candidate=candidate,
        receipt=receipt,
        **x,
        human_1000=x["above_target"],
        below_target=x["upper"] < 0.5,
        human_elo=None,
        performance_index=index(x["score"]),
        index_interval=[index(x["lower"]), index(x["upper"])],
        conditional_on_independent_custody=True,
    )


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pe._strict)


def main(argv=None, *, custody=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    if not custody:
        parser.add_argument("witness", type=Path)
        for key in ("candidate", "spec", "receipt"):
            parser.add_argument("--" + key, required=True)
        parser.add_argument(
            "--excluded", type=Path, help="additional required exposure list"
        )
    args = parser.parse_args(argv)
    try:
        ledger = _read(args.campaign)
        if custody:
            result = dict(spec=pe._digest(ledger["spec"]), witness=stamps(ledger))
        else:
            result = audit(
                ledger,
                _read(args.witness),
                candidate=args.candidate,
                spec=args.spec,
                receipt=args.receipt,
                excluded=_read(args.excluded) if args.excluded else [],
            )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main(custody=True)
