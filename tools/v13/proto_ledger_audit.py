"""Join every audited development ply to one instrumented search or a zero-cost certificate."""

from collections import Counter
import json
from pathlib import Path
import sys
from . import proto_ledger as p
from .dev_replay import digest, require, DEV


def summarize(name, pairs, x, y):
    from scripts.p2 import p2analyze as a

    n = len(pairs)
    require(
        n > 0
        and all(
            len(pair) == 2 and {row["black"] for row in pair} == {True, False}
            for pair in pairs.values()
        ),
        "cluster",
    )

    def score(sample):
        return sum(row["score"] for pair in sample for row in pair) / (2 * n)

    lb = a.boot(pairs, score, n=4000, seed=12345)[2]
    ratios = {}
    for key in ("tree", "sent", "requested", "union", "double_charge"):
        clusters = {
            i: tuple(sum(g[k] for g in chunk) for k in (key, "nx", "ec", "ny"))
            for i, chunk in pairs.items()
        }

        def ratio(sample):
            u, m, v, r = map(sum, zip(*sample))
            require(m > 0 and v > 0 and r > 0, "zero cost")
            return u * r / (v * m)

        val = ratio(clusters.values())
        require(val == x[key] * y["moves"] / (x["moves"] * y["ec"]), "paired costs")
        ratios[key] = dict(
            estimate=val,
            upper=a.boot_quantile(clusters, ratio, 0.95, n=4000, seed=6789),
        )
    return dict(
        arm=name,
        score=score(pairs.values()),
        lower=lb,
        games=2 * n,
        X=dict(x),
        A1=dict(y),
        ratios=ratios,
    )


def check(name, dest):
    ids, info, games = p.sources(name)
    report = json.loads((dest / (name + ".json")).read_text())
    path = dest / (name + ".jsonl")
    provenance = report["evidence"]
    require(
        all(ids[k] == provenance[k] for k in ids)
        and provenance["trace"] == digest(path)
        and report["source"] == digest(Path(p.__file__))
        and report["patch"] == digest(Path(p.__file__).with_suffix(".patch"))
        and report["rc"] == p.RC
        and report["obs"] == info["observer"]
        and report["rc_binary"] == info["binary"]
        and report["weights"] == info["weights"],
        "provenance",
    )
    reference = Path("docs/research") / (
        "quartz-proto-20270101/ARENA.json"
        if name == "k04"
        else f"quartz-joint-20270101/{name.upper()}.json"
    )
    bench = json.loads(reference.read_text())
    require(all(bench[k] == v for k, v in ids.items()), "source data")
    n = len(info["openings"])
    require(len(games) == 4 * n == provenance["games"], "game count")
    data = {key: {i: [] for i in range(n)} for key in ("GQ4", "GQ")}
    counts = {key: (Counter(), Counter()) for key in data}
    trace = iter(map(json.loads, path.read_text().splitlines()))
    for g in games:
        i, arm, other, black = g["key"]
        require(
            type(black) is bool and other == "A1" and 0 <= i < n and arm in data, "key"
        )
        x, y = Counter(), Counter()
        op = info["openings"][i]
        require(g["opening"] == op["opening_id"], "assignment")
        for ply, r in enumerate(g["moves"], start=len(op["moves"])):
            v = next(trace)
            require(
                v["key"] == g["key"]
                and v["seed"] == r["seed"]
                and v["ply"] == ply
                and v["best"] == r["best"]
                and v["side"] == r["side"],
                "alignment",
            )
            if (ply % 2 == 0) == black:
                require(r["side"] == "X" and r["arm"] == arm, "candidate")
                x.update(moves=1, slots=r["slots"], sims=r["it"])
                if r["skipped"]:
                    require(
                        v.get("skip") is True
                        and "work" not in v
                        and r["ec"]
                        == r["it"]
                        == r["nb"]
                        == r["rows"]
                        == r["slots"]
                        == 0,
                        "skip",
                    )
                    x.update(skips=1)
                else:
                    require(
                        v["original"]["best"] == r.get("proposed", r["best"])
                        and all(
                            v["original"][k] == r[k]
                            for k in ("rows", "ec", "it", "slots", "nb", "batches")
                        ),
                        "replay",
                    )
                    require(r.get("visits", v["visits"]) == v["visits"], "visits")
                    require(
                        r["nb"] == len(r["batches"])
                        and r["ec"] == r["rows"] == sum(r["batches"]),
                        "physical",
                    )
                    z = p.cost(v["work"], r["batches"], r["slots"])
                    x.update(z)
                    x.update(replayed=1)
            else:
                require(
                    r["arm"] == "A1"
                    and r["side"] == "Y"
                    and v["ec"] == r["ec"] == r["rows"] == r["slots"]
                    and v["batches"] == r["nb"],
                    "A1",
                )
                y.update(
                    moves=1, ec=r["ec"], calls=r["nb"], slots=r["slots"], sims=r["it"]
                )
        # Sensitivity only. The original A1 cost keeps its literal definition.
        x.update(union=x["tree"] + x["unused"], double_charge=x["tree"] + x["sent"])
        counts[arm][0].update(x)
        counts[arm][1].update(y)
        data[arm][i].append(
            dict(
                black=black,
                score=g["score"],
                tree=x["tree"],
                sent=x["sent"],
                requested=x["requested"],
                union=x["union"],
                double_charge=x["double_charge"],
                nx=x["moves"],
                ny=y["moves"],
                ec=y["ec"],
            )
        )
    require(
        next(trace, None) is None
        and sum(c[0]["replayed"] for c in counts.values()) == provenance["moves"],
        "coverage",
    )
    results = {arm: summarize(arm, d, *counts[arm]) for arm, d in data.items()}
    for arm, z in results.items():
        target = bench["results"][arm]
        require(
            z["score"] == target["score"]
            and z["lower"] == target["original_resampling"]["score_lower"]
            and z["ratios"]["sent"]["upper"]
            == target["original_resampling"]["ratio_upper"],
            "bootstrap",
        )
    return dict(meta=report, reference=digest(reference), results=results)


def main(paths):
    out = dict(
        **DEV,
        auditor=digest(Path(__file__)),
        protocol=digest(Path("docs/research/quartz-proto-20270101/LEDGER_PROTOCOL.md")),
        cohorts={},
    )
    for k in ("veto", "replica", "k04"):
        (here,) = [p for p in paths if (p / (k + ".json")).is_file()]
        out["cohorts"][k] = check(k, here)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(list(map(Path, sys.argv[1:])))
