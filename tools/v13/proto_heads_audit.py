"""Independently recount all K08 strata and paired bounds after raw rules replay."""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean

from . import proto_heads as p
from .dev_replay import GAMES, require, digest

TREATMENTS = ("OO", "CO", "OC", "CC")
SEEDS = (4109201, 4109202, 4109203)
FAMILIES = sorted(set(GAMES.values()))


def transfer(omissions, seeds, mismatches, overlap):
    require(
        set(omissions) == set(FAMILIES) and set(seeds) == set(map(str, SEEDS)), "strata"
    )
    return (
        not mismatches
        and not overlap
        and all(x["joint"][0] > 0 for x in [*omissions.values(), *seeds.values()])
    )


def recount(games):
    """Games are matched across the four treatments, seats, seeds, and lanes."""
    groups = defaultdict(dict)
    require(len(games) == 216, "size")
    for g in games:
        seed, k, seat, m = [
            g[t] for t in ("training_seed", "lane", "q_seat", "treatment")
        ]
        require(
            seed in SEEDS
            and k in GAMES
            and m in TREATMENTS
            and seat in (-1, 1)
            and g["rank"] == 0
            and g["seed"] == p.search_seed(k, 0)
            and g["result"] in ("W", "D", "L", "C"),
            "keys",
        )
        group = groups[seed, k, seat]
        require(m not in group, "duplicate")
        group[m] = g
    require(
        len(groups) == 54
        and all(
            len(gr) == 4 and len({g["opening"] for g in gr.values()}) == 1
            for gr in groups.values()
        ),
        "match",
    )

    def bounds(m, omit=None, seed=None):
        families = []
        for f in FAMILIES:
            if f == omit:
                continue
            scores = [
                g[m]["result"]
                for (s, k, seat), g in groups.items()
                if GAMES[k] == f and (seed is None or s == seed)
            ]
            low = Fraction(2 * scores.count("W") + scores.count("D"), 2 * len(scores))
            families.append((low, low + Fraction(scores.count("C"), len(scores))))
        return [mean(col) for col in zip(*families, strict=True)]

    def effects(**kw):
        oo, co, oc, cc = [bounds(m, **kw) for m in TREATMENTS]
        joint = [float(cc[i] - oo[1 - i]) for i in (0, 1)]
        cross = [float(cc[i] + oo[i] - co[1 - i] - oc[1 - i]) for i in (0, 1)]
        return dict(joint=joint, interaction=cross)

    return dict(
        all=effects(),
        scores={m: list(map(float, bounds(m))) for m in TREATMENTS},
        omissions={f: effects(omit=f) for f in FAMILIES},
        seeds={str(s): effects(seed=s) for s in SEEDS},
    )


def compare(a, b):
    require(
        len(a) == len(b) == 2
        and all(abs(x - y) < 1e-12 for x, y in zip(a, b, strict=True)),
        "bounds",
    )


def main():
    from . import joint_heads_play as old, joint_heads_replay as audit

    data = p.prepare()
    prior = p.read(p.OLD / "HEADS_PLAY.json")
    require(prior["audit"] == digest(Path(audit.__file__)), "audit code")
    with p.bind(old, data):
        audit.audit()
    source = p.ROOT / "HEADS_PLAY.json"
    report = p.read(source)
    full = p.ROOT / "checked.json"
    require(report["report_digest"] == digest(full), "reconstructed data")
    table = recount(p.read(full)["games"])
    for m in TREATMENTS:
        compare(table["scores"][m], report["summary"][m]["all"]["macro"])
    for key in ("joint", "interaction"):
        compare(table["all"][key], report["effects"]["all"][key])
        for s, v in table["seeds"].items():
            compare(v[key], report["effects"]["strata"]["training_seed"][s][key])
    eligible = transfer(
        table["omissions"],
        table["seeds"],
        report["null_cost_mismatches"],
        report["overlap"],
    )
    result = dict(
        **report,
        source=digest(Path(p.__file__)),
        replay=digest(Path(__file__)),
        paired=table,
        advance_for_development=eligible,
        raw_summary=digest(source),
    )
    dest = p.ROOT / "HEADS.json"
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if dest.exists():
        require(dest.read_text() == rendered, "recount drift")
    else:
        with dest.open("x") as f:
            f.write(rendered)
    print("K08", digest(dest), table["all"], eligible)


if __name__ == "__main__":
    main()
