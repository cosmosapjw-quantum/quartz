"""Release decision sensitivity and exact after-search replay, development only."""

from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from . import a3_clock as c, a3_package as pkg, a3_runtime as rt, dev_replay as d
from .dev_replay import digest, require


def uncertainty(results):
    import numpy as np

    rng = np.random.default_rng(7631001)
    replicates = 10000
    table = {(r["lane"], r["rank"], r["seat"], r["model"]): r for r in results}
    require(len(table) == len(results) == 270, "records")
    folds = Counter(d.GAMES.values())

    def stats(k, i, side):
        r = table[k, i, side, "TR"]
        score = {"W": 1, "D": 0.5, "L": 0}[r["result"]]

        def cost(who):
            w = r[who]
            return [w["work"].get("logical_blocks", 0), w["clock"]["n"]]

        return [
            score,
            score if not r["late"] else 0,
            *cost("candidate"),
            *cost("opponent"),
        ]

    agg = np.zeros((replicates, 4))
    raw = np.zeros(4)
    for f, lanes in folds.items():
        base = np.zeros(6)
        boot = np.zeros((replicates, 6))
        for k, group in d.GAMES.items():
            if f != group:
                continue
            v = np.asarray(
                [[stats(k, i, side) for side in (-1, 1)] for i in range(3)]
            ).sum(1)
            base += v.sum(0)
            boot += v[rng.integers(0, 3, size=(replicates, 3))].sum(1)

        def measures(x):
            return np.stack(
                [
                    x[..., 0] / (6 * lanes),
                    x[..., 1] / (6 * lanes),
                    x[..., 2] / x[..., 3],
                    x[..., 4] / x[..., 5],
                ],
                axis=-1,
            ) / len(folds)

        raw += measures(base)
        agg += measures(boot)
    require(np.all(agg[:, 3] > 0), "ratio")
    return dict(
        replicates=replicates,
        score=float(raw[0]),
        score_p05=float(np.quantile(agg[:, 0], 0.05)),
        timely=float(raw[1]),
        timely_p05=float(np.quantile(agg[:, 1], 0.05)),
        ratio=float(raw[2] / raw[3]),
        ratio_p95=float(np.quantile(agg[:, 2] / agg[:, 3], 0.95)),
    )


def early():
    path = c.ROOT / "abort01/go9_cn.partial"
    with gzip.open(path, "rt") as f:
        games = list(map(json.loads, f))
    arms = {}
    for arm in c.ARMS:
        subset = [g for g in games if g["model"] == arm]
        counts = Counter(g["result"] for g in subset)
        missing = 6 - len(subset)
        s = counts["W"] + counts["D"] / 2
        arms[arm] = dict(
            registered=6,
            completed=len(subset),
            missing=missing,
            wdlc=[counts[i] for i in "WDLC"],
            range_go=[s / 6, (s + missing + counts["C"]) / 6],
        )
    return dict(
        sha=digest(path),
        complete=len(games),
        arms=arms,
        requests=sum(len(g["turns"]) for g in games),
        late=sum(t["e2e_ns"] > 8000000 for g in games for t in g["turns"]),
    )


def extra(dest, report):
    from .alpha_bench import summarize

    out = []
    root = c.a.ROOT / "install" / pkg.NAME
    require(
        digest(root / "bin/endings") == pkg.verify(pkg.ZIP)["files"]["bin/endings"],
        "solver",
    )
    with ExitStack() as st:
        proc = rt.solver(st, root)
        for k in sorted(rt.CAP):
            path = c.ROOT / "raw" / (k + ".gz")
            require(
                digest(path) == report["raw"][k]["stream"]
                and digest(path.with_suffix(".json")) == report["raw"][k]["metadata"],
                "panel binding",
            )
            require(digest(path) == c.p.read(path.with_suffix(".json"))["raw"], "data")
            with gzip.open(path, "rt") as f:
                for g in map(json.loads, f):
                    for t in g["turns"]:
                        h = g["moves"][: t["ply"]]
                        if not rt.eligible(k, h):
                            continue
                        decision = rt.before(proc, k, h)
                        z = rt.finish(proc, k, h, t["response"])
                        row = dict(
                            lane=k, history=h, arm=g["model"], actor=t["actor"], **z
                        )
                        require(
                            z["exact"]["delta"] >= 0
                            and (z["action"] == z["exact"]["original"])
                            == (z["exact"]["delta"] == 0),
                            "pointwise",
                        )
                        require(
                            decision["exact"]["values"] == z["exact"]["values"]
                            and decision["exact"]["value"]
                            == max(u for _, _, u in z["exact"]["values"]),
                            "exact-first",
                        )
                        row.update(
                            first=decision["action"],
                            time=decision["client_ns"],
                            old_ns=t["e2e_ns"],
                            work=t["response"]["sims_total"],
                            gpu=t["response"]["gpu_blocks"],
                            neural=t["work"]["real_rows"],
                        )
                        out.append(row)
    unique = {(r["lane"], tuple(r["history"]), r["exact"]["original"]) for r in out}
    path = dest / "endings.json"
    path.write_text(d.encode(out))
    return dict(
        raw=digest(path),
        queries=len(out),
        first_ns=summarize([r["time"] for r in out]),
        recorded_ns=summarize([r["old_ns"] for r in out]),
        different=sum(r["first"] != r["action"] for r in out),
        avoided={k: sum(r[k] for r in out) for k in ("work", "gpu", "neural")},
        unique_inputs=len(unique),
        improved=sum(r["exact"]["delta"] > 0 for r in out),
        gain=sum(r["exact"]["delta"] for r in out),
        unique_improved=len(
            {
                (r["lane"], tuple(r["history"]), r["exact"]["original"])
                for r in out
                if r["exact"]["delta"] > 0
            }
        ),
        per_lane={
            k: dict(Counter(r["exact"]["delta"] for r in out if r["lane"] == k))
            for k in rt.CAP
        },
        extra_ns=summarize([r["exact"]["extra_ns"] for r in out]),
    )


def run():
    doc = c.a.DOC
    dest = c.a.ROOT / "review"
    report = c.p.read(doc / "CLOCK.json")
    stats = uncertainty(report["results"])
    require(
        abs(stats["ratio"] - report["arms"]["TR"]["family_per_move"]["ratio"]) < 1e-10
        and abs(stats["score"] - report["arms"]["TR"]["macro"][0]) < 1e-10,
        "reconstruct",
    )
    abort = early()
    score = stats["score"]
    tr_go = report["lanes"]["go9_cn"]["TR"]["macro"][0]
    abort["first_attempt_TR"] = [
        score + (x - tr_go) / 7 for x in abort["arms"]["TR"]["range_go"]
    ]
    data = dict(
        **d.DEV,
        candidate=dict(
            version=pkg.VERSION,
            model="TR",
            seed=c.SEED,
            gate="veto where supported",
            observer="plastic_ctm",
            checkpoint=c.assets()["TR"][1],
            engine=c.NATIVE,
        ),
        source=digest(Path(__file__)),
        panel=digest(doc / "CLOCK.json"),
        screen=stats,
        abort=abort,
        extra=extra(dest, report),
        thresholds=dict(logical_upper=0.70, score_lower=0.45),
        independent=False,
        propose=False,
    )
    (dest / "REVIEW.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(data)


if __name__ == "__main__":
    run()
