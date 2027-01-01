"""Reconstruct expenditures and opening-cluster sensitivity from the alpha.4 games."""

from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean
import numpy as np
from . import a4_clock as c, a3_audit as prev, a4_package as pkg, dev_replay as d
from .dev_replay import require, digest

FIELDS = ("logical_blocks", "rows", "calls", "sims", "ns")
SIDE = ("candidate", "opponent")
SEED = 8464001
N = 10000


def fold(g):
    work = {side: Counter() for side in SIDE}
    for t in g["turns"]:
        w = work["opponent" if t["actor"] == "ref" else "candidate"]
        w.update(n=1, late=int(t["ns"] > 8000000), ns=t["ns"])
        if t["response"] is None:
            require(
                g["model"] == t["actor"] == "FAST" and t["exact"]["skipped_search"],
                "bypass",
            )
            w.update(
                exact=1, hits=int(t["exact"]["cache_hit"]), nodes=t["exact"]["nodes"]
            )
        else:
            w.update(prev.work(t))
    if g["failure"]:
        require(g["result"] == "C", "aborted")
        fail = g["failure"]
        work["opponent" if fail["actor"] == "ref" else "candidate"].update(
            failed=1, failed_ns=fail["ns"]
        )
    return dict(
        **{k: g[k] for k in ("lane", "model", "seat", "rank", "result")},
        late=bool(work["candidate"]["late"] or work["candidate"]["failed"]),
        **work,
    )


def metric(rows):
    by_family = {}
    total = {}
    for side in SIDE:
        total[side] = sum((Counter(x[side]) for x in rows), Counter())
    for fam in sorted(set(d.GAMES.values())):
        group = [g for g in rows if d.GAMES[g["lane"]] == fam]
        if not group:
            continue
        rates = {}
        for side in SIDE:
            count = sum(g[side].get("n", 0) for g in group)
            require(count > 0, "missing moves")
            rates[side] = {
                k: sum(g[side].get(k, 0) for g in group) / count for k in FIELDS
            }
        by_family[fam] = dict(
            score=prev.score(group), timely=prev.score(group, True), **rates
        )
    rates = {
        s: {k: mean(m[s][k] for m in by_family.values()) for k in FIELDS} for s in SIDE
    }
    ratios = {
        k: prev.ratio(rates["candidate"][k], rates["opponent"][k]) for k in FIELDS
    }
    return dict(
        wdlc=[sum(x["result"] == z for x in rows) for z in "WDLC"],
        late_games=sum(g["late"] for g in rows),
        score=prev.score(rows),
        timely=prev.score(rows, True),
        totals=total,
        per_move=rates,
        ratios=ratios,
        families=by_family,
    )


def screen(rows):
    idx = {(x["lane"], x["rank"], x["seat"], x["model"]): x for x in rows}
    require(len(idx) == len(rows) == 324, "panel")
    rng = np.random.default_rng(SEED)

    def one(lane, i, seat, model):
        x = idx[lane, i, seat, model]
        lo = {"W": 1, "D": 0.5, "L": 0, "C": 0}[x["result"]]
        return [
            lo,
            lo + int(x["result"] == "C"),
            lo * (not x["late"]),
            *[
                n
                for s in SIDE
                for n in (x[s].get("logical_blocks", 0), x[s].get("n", 0))
            ],
        ]

    estimates = np.zeros((N + 1, len(c.ARMS), 5))
    families = sorted(set(d.GAMES.values()))
    for fam in families:
        sums = np.zeros((N + 1, len(c.ARMS), 7))
        lanes = [k for k, v in d.GAMES.items() if v == fam]
        for k in lanes:
            items = np.array(
                [
                    [[one(k, i, side, m) for m in c.ARMS] for side in (1, -1)]
                    for i in range(3)
                ],
                dtype=float,
            ).sum(1)
            sums[0] += items.sum(0)
            sums[1:] += items[rng.integers(0, 3, (N, 3))].sum(1)
        require(np.all(sums[:, :, [4, 6]] > 0), "no paired work")
        estimates[:, :, :3] += sums[:, :, :3] / (6 * len(lanes))
        estimates[:, :, 3:] += sums[:, :, [3, 5]] / sums[:, :, [4, 6]]
    estimates /= len(families)
    j = c.ARMS.index("FAST")
    x = estimates[:, j]
    require(np.all(x[:, 4] > 0), "zero baseline")
    z = x[:, 3] / x[:, 4]
    diffs = {}
    for i, arm in enumerate(c.ARMS[:-1]):
        diffs[arm] = [
            float(np.quantile(x[1:, a] - estimates[1:, i, 1 - a], p))
            for a, p in [(0, 0.05), (1, 0.95)]
        ]
    return dict(
        seed=SEED,
        n=N,
        score=float(x[0, 0]),
        score_p05=float(np.quantile(x[1:, 0], 0.05)),
        timely_p05=float(np.quantile(x[1:, 2], 0.05)),
        ratio=float(z[0]),
        ratio_p95=float(np.quantile(z[1:], 0.95)),
        paired_differences=diffs,
    )


def main():
    raw = {}
    rows = []
    times = []
    manifest = pkg.verify(pkg.ZIP)
    for k in d.GAMES:
        path = c.DEST / (k + ".gz")
        info = c.read(path.with_suffix(".json"))
        raw[k] = digest(path)
        cfg = info["contract"]
        require(
            raw[k] == info["raw"]
            and cfg["source"] == digest(Path(c.__file__))
            and cfg["protocol"] == digest(c.a.DOC / "PROTOCOL.md")
            and cfg["weights"]["TR"] == manifest["models"]["TR"],
            "binding",
        )
        with gzip.open(path, "rt") as fp:
            for g in map(json.loads, fp):
                rows.append(fold(g))
                times.extend(t["ns"] for t in g["turns"])
    arms = {a: metric([g for g in rows if g["model"] == a]) for a in c.ARMS}
    ci = screen(rows)
    require(
        abs(ci["score"] - arms["FAST"]["score"][0]) < 1e-10
        and abs(ci["ratio"] - arms["FAST"]["ratios"]["logical_blocks"]) < 1e-10,
        "reconstruction",
    )
    out = dict(
        **d.DEV,
        version=pkg.VERSION,
        zip=digest(pkg.ZIP),
        source=digest(Path(__file__)),
        clock=digest(Path(c.__file__)),
        raw=raw,
        arms=arms,
        results=rows,
        requests=len(times),
        late=sum(t > 8000000 for t in times),
        p99_ns=float(np.quantile(times, 0.99)),
        screen=ci,
        independent=False,
        propose=False,
    )
    for name, r in arms.items():
        print(name, r["wdlc"], r["score"], r["timely"], r["late_games"], r["ratios"])
    print(len(times), out["late"], out["p99_ns"], ci)
    (c.a.ROOT / "review/REVIEW.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
