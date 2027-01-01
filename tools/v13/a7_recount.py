"""Verify row provenance from actual game records, not just shared input features."""

from contextlib import closing
import json
from .a7_mix import D, C3, read, joined, match, l, q, orbit
from .dev_replay import require, digest, fingerprint


def main():
    raw = read(D / "result.json")
    out = dict(original=digest(D / "result.json"), arms={})
    with closing(l.PlanesEncoder(q.wire())) as enc:
        for k in (3, 4):
            group = {}
            for arm in ("M", "S"):
                games = (
                    read(C3 / "games.gz")[:32] if k == 3 else read(D / (arm + ".gz"))
                )
                ops = read(C3 / "roster.json" if k == 3 else D / "design.json")["train"]
                require(
                    fingerprint(games) == raw["rounds"][k - 3]["metrics"][arm]["games"],
                    "games",
                )
                group[arm] = joined(games, ops, enc)
            for arm, rows in match(group).items():
                key = arm + str(k)
                stored = D / (key + ".gz")
                require(rows == read(stored), "selection")
                sf = group[arm]["sf"]
                ids = {id(x) for x in sf}
                features = {orbit(x) for x in sf}
                n = sum(id(x) in ids for x in rows)
                require((arm == "S") == (n == 0), "source")
                shared = sum(orbit(x) in features for x in rows)
                require(
                    shared == raw["rounds"][k - 3]["counts"][arm]["sf_selected"],
                    "prior diagnostic",
                )
                out["arms"][key] = dict(
                    rows=len(rows),
                    source_sf=n,
                    source_self=len(rows) - n,
                    sf_orbit_overlap=shared,
                    archive=digest(stored),
                )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
