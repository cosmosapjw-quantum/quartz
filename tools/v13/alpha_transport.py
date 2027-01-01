"""Prospective alpha.3 training policy repair. Fixed rows only, exact rationals."""

from fractions import Fraction as F
from pathlib import Path
import json
from .dev_replay import DEV, digest, fingerprint, require

PIN = "cd550644e5a597eaad2c11f92724858ea54d2ea1ca9ddcc41db34d265b62010e"
TRAIN = "1c8a0a6e9dbe0d7bf889aef504f219dde2149e70eeb194103f1f922c4244e2c1"


def transport(p, bounds):
    """Require a normalized rational policy (sparse allowed) and WDL bounds."""
    b = {i: (lo, hi) for i, lo, hi in bounds}
    require(
        b
        and len(b) == len(bounds)
        and all(
            type(i) is int
            and i >= 0
            and type(lo) is int
            and type(hi) is int
            and -1 <= lo <= hi <= 1
            for i, lo, hi in bounds
        ),
        "bounds",
    )
    require(
        set(p) <= b.keys()
        and all(type(i) is int and type(w) in (int, F) and w >= 0 for i, w in p.items())
        and sum(p.values()) == 1,
        "probabilities",
    )
    floor = max(lo for lo, _ in b.values())
    bad = {i for i, (_, hi) in b.items() if hi < floor}
    best = {i for i, (lo, _) in b.items() if lo == floor}
    share = sum((F(p.get(i, 0)) for i in bad), F()) / len(best)
    q = {
        i: F(0) if i in bad else F(p.get(i, 0)) + (share if i in best else 0) for i in b
    }
    return q, sum((F(p.get(i, 0)) * (floor - b[i][1]) for i in bad), F())


def conditional(p, bounds):
    remaining = [i for i, _, hi in bounds if not any(lo > hi for _, lo, _ in bounds)]
    z = sum((F(p.get(i, 0)) for i in remaining), F())
    return {i: F(p.get(i, 0)) / z if z else F(1, len(remaining)) for i in remaining}


def lower(q, p, bounds):
    """Minimum expected utility change on the rectangular uncertainty set."""
    total = F()
    for i, lo, hi in bounds:
        d = q.get(i, 0) - p.get(i, 0)
        total += d * (lo if d >= 0 else hi)
    return total


def example():
    p = {0: F(1, 2), 1: F(1, 2)}
    b = [[0, 0, 0], [1, -1, 1], [2, 1, 1]]
    y = [0, -1, 1]

    def utility(x):
        return sum(y[i] * w for i, w in x.items())

    q, g = transport(p, b)
    return dict(
        policy=[0.5, 0.5, 0],
        bounds=b,
        values=y,
        conditional_gain=float(utility(conditional(p, b)) - utility(p)),
        transport_gain=float(utility(q) - utility(p)),
        guarantee=float(g),
    )


def run():
    from . import alpha_learn as a
    from .deep_train_audit import panel_training

    path = a.ROOT / "fit/labels.json"
    rows = panel_training()
    require(digest(path) == PIN and fingerprint(rows) == TRAIN, "training identity")
    record = json.loads(path.read_text())
    old = {(r["lane"], r["i"]): dict(r["target"]) for r in record["records"]}
    counts = {}
    changed = []
    totals = [F(), F(), F()]
    for lane, rr in record["values"].items():
        counts[lane] = len(rr)
        for i, (row, x) in enumerate(zip(rows[lane], rr, strict=True)):
            bounds = x["bounds"]
            require(
                x["i"] == i
                and x["player"] == row["player"]
                and [r[0] for r in bounds] == row["legal"],
                "training alignment",
            )
            visits = row["visit_probs"]
            require(
                dict(a.condition(row["legal"], visits, bounds))
                == old.get((lane, i), dict(visits)),
                "PR provenance",
            )
            weights = {j: F(w) for j, w in visits}
            z = sum(weights.values())
            require(
                z > 0 and len(weights) == len(visits), "positive training distribution"
            )
            p = {j: w / z for j, w in weights.items()}
            q, g = transport(p, bounds)
            prior = conditional(p, bounds)
            gains = [
                lower(q, p, bounds),
                lower(prior, p, bounds),
                lower(q, prior, bounds),
            ]
            require(
                gains[0] == g
                and g >= 0
                and sum(q.values()) == sum(prior.values()) == 1,
                "bound",
            )
            totals = [v + w for v, w in zip(totals, gains, strict=True)]
            if g > 0:
                changed.append(
                    dict(
                        lane=lane,
                        i=i,
                        gains=list(map(str, gains)),
                        same_as_conditioning=all(
                            v == prior.get(j, 0) for j, v in q.items()
                        ),
                        transport=[[j, str(v)] for j, v in q.items() if v],
                    )
                )
    n = sum(counts.values())
    require(n == 856 and len(changed) == 3, "cohort")
    return dict(
        **DEV,
        prospective="alpha.3",
        fitted=False,
        source=digest(Path(__file__)),
        training=TRAIN,
        labels=PIN,
        lanes=counts,
        n=n,
        order=["transport-CC", "PR-CC", "transport-PR"],
        changed=changed,
        mean_lower=[float(v / n) for v in totals],
        example=example(),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
