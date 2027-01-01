"""Game-independent diagnostics on the unchanged, frozen panel-v1 estimand.

Leave-one-out and mixture envelopes are descriptive, not new confidence claims.
Never splice separate panels, conflate other pools or authorize promotions.
"""

import argparse
import json
import math
from pathlib import Path
from . import panel_elo as pe


def describe(report):
    by = report["by_anchor"]
    scores = {k: by[k]["score"] for k in pe.ROLES}
    drop = {}
    for omit in pe.ROLES:
        keep = [v for k, v in scores.items() if k != omit]
        p = math.fsum(keep) / len(keep)
        drop[omit] = dict(score=p, elo=pe._elo(p))
    rolling = report["rolling"]
    lower = min(scores.values())
    upper = max(scores.values())
    return dict(
        without=drop,
        range_all_mixtures=[lower, upper],
        point_sign_invariant=lower > 0.5 or upper < 0.5 or lower == upper == 0.5,
        saturation=[k for k in pe.ROLES if by[k]["saturated"]],
        random_saturated=by["random"]["saturated"],
        parent_discordance=bool(
            rolling and (rolling["score"] - 0.5) * (report["panel"]["score"] - 0.5) < 0
        ),
        sensitivity_only=True,
    )


def compare(new, old):
    """Compare points on the same scale. No inferential test on different openings."""
    for record in (new, old):
        if record["panel_id"] != pe._panel_id(
            record["game"], record["protocol"], record["anchors"]
        ):
            raise ValueError("bad panel identity")
    if (
        new["panel_id"] != old["panel_id"]
        or new["candidate"] == old["candidate"]
        or new["checkpoint"] <= old["checkpoint"]
    ):
        raise ValueError("require two ordered candidates on the same scale")
    diffs = {
        k: new["by_anchor"][k]["score"] - old["by_anchor"][k]["score"] for k in pe.ROLES
    }
    return dict(
        by_anchor=diffs,
        range_all_mixtures=[min(diffs.values()), max(diffs.values())],
        descriptive_only=True,
    )


def assess(*, campaign=False, **ledger):
    if type(campaign) is not bool:
        raise ValueError("boolean campaign flag")
    out = (pe.campaign if campaign else pe.rate_panel)(**ledger)
    previous = None
    for record in out["attempts"] if campaign else [out]:
        if record.get("void"):
            continue
        record["stability"] = describe(record)
        if previous and previous["candidate"] != record["candidate"]:
            record["stability"]["change"] = compare(record, previous)
        previous = record
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--campaign", action="store_true")
    args = parser.parse_args()
    try:
        data = json.loads(
            args.ledger.read_text(encoding="utf8"), object_pairs_hook=pe._strict
        )
        print(
            json.dumps(
                assess(campaign=args.campaign, **data), sort_keys=True, allow_nan=False
            )
        )
    except (OSError, TypeError, ValueError) as err:
        parser.error(str(err))
