"""K08. Keep visits untouched and label only verified unique defenses."""

from collections import Counter
from contextlib import closing
import gzip
from itertools import groupby
import json
import math
from pathlib import Path

from .dev_replay import BIN, DEV, digest, fingerprint, require

BASE = Path(__file__).resolve().parents[2]
HEADS = BASE / "docs/research/quartz-proto-20270101/HEADS.json"
PIN = "adeb5186c038c457a34fd4235186afad331d7c79187bded8e84541191e33d02a"


def _legal(state, player):
    actions = state["legal"]
    require(
        state["finished"] is False
        and type(state["player"]) is int
        and state["player"] == player
        and all(type(a) is int and a >= 0 for a in actions)
        and len(actions) == len(set(actions)),
        "legal set",
    )
    return actions


def _defense(actions, candidate, player, after):
    """A sufficient two-ply test using an authoritative, pure rules oracle."""
    if len(actions) < 2:
        return None
    child = after(candidate)
    if child["finished"]:
        return None
    replies = _legal(child, -player)
    if not replies:
        return None
    for reply in replies:
        end = after(candidate, reply)
        require(type(end["finished"]) is bool, "missing terminal information")
        if end["finished"]:
            require(
                type(end["outcome_p1"]) in (int, float)
                and end["outcome_p1"] in (-1, 0, 1),
                "outcome",
            )
            if end["outcome_p1"] == -player:
                return None
    for other in actions:
        if other == candidate:
            continue
        child = after(other)
        if child["finished"] or candidate not in _legal(child, -player):
            return None
        end = after(other, candidate)
        if not (
            end["finished"] is True
            and type(end["outcome_p1"]) in (int, float)
            and end["outcome_p1"] == -player
        ):
            return None
    return candidate


def trace(state, chosen, visits, after=None):
    """Report the action and raw policy separately. Never infer a proof from support.

    Caller supplies legal, complete, alternating, two-player state dictionaries.
    Optional after(*moves) returns the state reached from this same root.
    No inference about deeper losses follows from avoiding a one-move reply.
    """
    player = state["player"]
    require(type(player) is int and player in (-1, 1), "player")
    legal = _legal(state, player)
    require(type(chosen) is int and chosen in legal, "choice")
    weights = {}
    for a, x in visits:
        require(
            type(a) is int
            and a in legal
            and a not in weights
            and type(x) in (int, float)
            and 0 <= x <= 1,
            "visits",
        )
        weights[a] = x
    require(abs(math.fsum(weights.values()) - 1) < 1e-5, "mass")
    return dict(
        chosen=chosen,
        visit_probs=[[a, x] for a, x in weights.items()],
        in_support=weights.get(chosen, 0) > 0,
        certified_defense=None
        if after is None
        else _defense(legal, chosen, player, after),
    )


def lines(ids, player):
    """Independent Omok geometry. Black needs exactly five. White can extend."""
    stones = set(ids[0::2] if player == 1 else ids[1::2])
    wins = []
    for a in sorted(set(range(225)) - set(ids)):
        y, x = divmod(a, 15)
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            n = 1
            for sign in (-1, 1):
                i, j = x + sign * dx, y + sign * dy
                while 0 <= i < 15 and 0 <= j < 15 and j * 15 + i in stones:
                    n += 1
                    i += sign * dx
                    j += sign * dy
            if n == 5 or (n > 5 and player == -1):
                wins.append(a)
                break
    return wins


def main():
    from . import proto_heads as p
    from .l02_architectures import PlanesEncoder

    require(digest(HEADS) == PIN, "heads")
    old = p.read(HEADS)
    full = p.ROOT / "checked.json"
    require(
        digest(full) == old["report_digest"] and digest(BIN) == old["binary"], "binding"
    )
    data = p.read(full)
    require(data["design"] == old["design"] and len(data["raw"]) == 108, "cohort")
    cases = []
    counts = Counter()
    with closing(PlanesEncoder(BIN)) as enc:
        for name, hashes in data["raw"].items():
            record = p.ROOT / (name + ".json")
            require(digest(record) == hashes["pair"], "pair")
            rec = p.read(record)
            lane = rec["contract"]["lane"]
            stream = p.ROOT / rec["file"]
            require(digest(stream) == hashes["stream"], "stream")
            with gzip.open(stream, "rt") as raw:
                groups = groupby(map(json.loads, raw), lambda r: r["q_seat"])
                for (seat, rows), game in zip(groups, rec["games"], strict=True):
                    ids = list(data["design"]["ops"][lane][0]["indices"])
                    require(seat == game["q_seat"], "seat")
                    counts["games"] += 1
                    for row in rows:
                        r = row["response"]
                        counts["turns"] += 1
                        a = r["chosen_idx"]
                        if dict(r["visit_probs"]).get(a, 0) <= 0:
                            require(
                                lane == "gomoku15_omok" and row["ply"] == len(ids),
                                "scope",
                            )

                            def after(*moves, lane=lane, ids=tuple(ids)):
                                counts["oracle_calls"] += 1
                                return enc.read(lane, [*ids, *moves])

                            root = after()
                            player = root["player"]
                            require(player == row["player"] == (-1) ** len(ids), "turn")
                            info = trace(root, a, r["visit_probs"], after)
                            require(
                                not info["in_support"]
                                and info["visit_probs"] == r["visit_probs"],
                                "policy",
                            )
                            own = lines(ids, player)
                            other = lines(ids, -player)
                            require(
                                not own
                                and other == [a]
                                and info["certified_defense"] == a,
                                "proof disagreement",
                            )
                            cases.append(
                                dict(
                                    pair=name,
                                    seat=seat,
                                    history=ids[:],
                                    state=fingerprint(ids),
                                    player=player,
                                    own=own,
                                    threats=other,
                                    legal=len(root["legal"]),
                                    sims=r["sims_total"],
                                    clock=r["clock"],
                                    **info,
                                )
                            )
                        ids.append(a)
    require(
        counts["turns"] == old["turns"]
        and counts["games"] == old["games"]
        and len(cases)
        == sum(
            x["off_support"] for group in old["work"].values() for x in group.values()
        ),
        "coverage",
    )
    out = dict(
        **DEV,
        source=digest(Path(__file__)),
        heads=PIN,
        binary=old["binary"],
        raw=old["report_digest"],
        counts=counts,
        distinct=len({x["state"] for x in cases}),
        distinct_boards=len(
            {
                (tuple(sorted(x["history"][::2])), tuple(sorted(x["history"][1::2])))
                for x in cases
            }
        ),
        cases=cases,
        certified=len(cases),
    )
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
