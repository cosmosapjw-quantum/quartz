"""Direct target-cohort test for two-seat games. No engine-to-human offset fit.

Only a trusted custodian can attest identity, sampling, time control, human
status, and actual play. A content hash checks integrity, not these facts.
"""

import argparse
import json
import math
from pathlib import Path
from . import panel_elo as pe


def check(ok, why):
    if not ok:
        raise ValueError(why)


def registration(spec, roster, candidate, attempt, previous):
    check(
        type(spec) is dict
        and set(spec)
        == {"game", "pool", "period", "clock", "rules", "target", "sampling"},
        "population",
    )
    for key in ("game", "pool", "period", "clock", "rules", "sampling"):
        pe._id(spec[key])
    check(
        type(spec["target"]) is int and type(attempt) is int and attempt > 0, "target"
    )
    pe._sha(candidate)
    check(isinstance(roster, list) and roster, "empty enrollment")
    for sample in roster:
        check(
            type(sample) is dict
            and set(sample) == {"opponent", "opening", "rating", "human", "established"}
            and sample["human"] is True
            and sample["established"] is True
            and type(sample["rating"]) is int
            and sample["rating"] == spec["target"],
            "ineligible",
        )
        pe._sha(sample["opening"])
        check(pe._sha(sample["opponent"]) != candidate, "self")
    return pe._digest([spec, roster, candidate, attempt, previous])


def audit(spec, attempts, witness, exclusions):
    check(
        type(attempts) is list
        and attempts
        and type(witness) is list
        and len(attempts) == len(witness)
        and type(exclusions) is list,
        "unsealed",
    )
    seen = {pe._sha(i) for i in exclusions}
    players = set()
    matches = set()
    previous = None
    out = []
    crossed = None
    for k, (run, seal) in enumerate(zip(attempts, witness, strict=True), 1):
        check(
            type(run) is dict and set(run) == {"candidate", "roster", "results"}, "slot"
        )
        stamp = registration(spec, run["roster"], run["candidate"], k, previous)
        previous = pe._digest([stamp, run["results"]])
        check(seal == dict(registration=stamp, receipt=previous), "unwitnessed history")
        for unit in run["roster"]:
            check(
                unit["opponent"] not in players and unit["opening"] not in seen,
                "reused unit",
            )
            players.add(unit["opponent"])
            seen.add(unit["opening"])
        if run["results"] is None:
            out.append(dict(attempt=k, void=True))
            continue
        check(
            type(run["results"]) is list and len(run["results"]) == len(run["roster"]),
            "missing pair",
        )
        hist = [0] * 5
        for unit, raw in zip(run["roster"], run["results"], strict=True):
            check(type(raw) is list and len(raw) == 2, "need two seats")
            j = 0
            for game, seat in zip(raw, (1, -1), strict=True):
                check(
                    type(game) is dict
                    and set(game)
                    == {
                        "seat",
                        "opponent",
                        "opening",
                        "score",
                        "record",
                        "candidate",
                        "spec",
                    }
                    and game["opponent"] == unit["opponent"]
                    and game["opening"] == unit["opening"]
                    and type(game["seat"]) is int
                    and game["seat"] == seat
                    and game["candidate"] == run["candidate"]
                    and game["spec"] == pe._digest(spec),
                    "mismatched game",
                )
                check(
                    pe._sha(game["record"]) not in matches
                    and type(game["score"]) in (int, float)
                    and game["score"] in (0, 0.5, 1),
                    "invalid result",
                )
                matches.add(game["record"])
                j += int(2 * game["score"])
            hist[j] += 1
        # A separate 5% campaign for one predeclared target, simultaneous two tails.
        barrier = math.log(2 * k * (k + 1) / pe.RISK)
        lo = pe._lower(hist, barrier)
        hi = 1 - pe._lower(hist[::-1], barrier)
        score = sum(i * n for i, n in enumerate(hist)) / (4 * sum(hist))
        passed = lo > 0.5
        if passed and crossed is None:
            crossed = dict(attempt=k, candidate=run["candidate"])
        out.append(
            dict(
                attempt=k,
                pairs=sum(hist),
                score=score,
                lower=lo,
                upper=hi,
                above_target=passed,
                void=False,
            )
        )
    return dict(
        spec=spec,
        reports=out,
        first_crossing=crossed,
        receipt=previous,
        absolute_elo=None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("witness", type=Path)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(), object_pairs_hook=pe._strict)

    print(
        json.dumps(
            audit(**read(args.ledger), witness=read(args.witness)),
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
