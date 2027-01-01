"""Opponent selection for a two-seat internal rating campaign, independent of training.

Commit the registration before playing. Verify against an independent copy of
the registration, result receipt and exclusion inventory. No score from a
training match or a moving anchor can authorize the transition.
"""

import argparse
import json
from pathlib import Path
from . import a5_elo as e


def decision(*, game, protocol, anchor, attempts, witness, exclusions):
    """Require an externally retained witness for every completed / void attempt.

    Exclusions are canonical opening/position hashes from training and other
    exposed panels. This routine cannot authenticate the custodian or certify
    the distribution, engine identities or signer of that evidence.
    """
    e._id(game)
    e._sha(anchor)
    e._sha(protocol)
    if (
        type(attempts) is not list
        or type(witness) is not list
        or len(attempts) != len(witness)
    ):
        raise ValueError("registration history length")
    if type(exclusions) is not list:
        raise ValueError("missing exclusions")
    exposed = {e._sha(x) for x in exclusions}
    phase = dict(
        game=game,
        protocol=protocol,
        anchor=anchor,
        mode="mixed",
        opponent_allowed=True,
        selfplay=True,
        external_labels=False,
        threshold=e.TARGET,
        crossing=None,
    )
    if not attempts:
        return phase
    report = e.campaign(attempts, game=game, protocol=protocol, anchor=anchor)
    for item, observed, expected in zip(
        attempts, report["attempts"], witness, strict=True
    ):
        if set(item["openings"]) & exposed:
            raise ValueError("evaluation exposed to training")
        if expected != {
            "registration": observed["registration"],
            "receipt": observed["receipt"],
        }:
            raise ValueError("registration or result receipt mismatch")
        if item["rows"] is not None and len(item["rows"]) != 2 * len(item["openings"]):
            raise ValueError("seal a full attempt or retain its void slot")
    first = report["first_crossing"]
    if first:
        phase.update(
            mode="selfplay_only",
            opponent_allowed=False,
            crossing=first["checkpoint"],
            crossing_model=first["candidate"],
        )
    return dict(**phase, receipt=report["receipt"], attempts=report["attempts"])


def allowed_training_sources(**ledger):
    """Never spawn the opponent from this function. Unknown ledgers fail closed."""
    result = decision(**ledger)
    return ("selfplay", "opponent") if result["opponent_allowed"] else ("selfplay",)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    record = json.loads(
        parser.parse_args().ledger.read_text(), object_pairs_hook=e._strict_object
    )
    print(json.dumps(decision(**record), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
