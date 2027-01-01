"""Adjudication after the live stream, with no pre-pass cost silently removed."""

from collections import Counter
import json
from pathlib import Path
import sys
from . import jan_independent as v, jan_stream as s
from .jan_tree import ROOT, d


def index(rows, k, n):
    z = {m: {} for m in (*v.MODES, "short", "long")}
    for pos, r in enumerate(rows):
        i = r["i"]
        kind = r["kind"]
        if pos < n * len(s.M):
            d.require(
                kind == s.M[(pos % len(s.M) + i) % len(s.M)] and i == pos // len(s.M),
                "arrival or exposure",
            )
        else:
            d.require(kind in ("short", "long"), "control overlap")
        d.require(
            r["lane"] == k and i not in z[kind] and 0 <= i < n,
            "duplicate or foreign row",
        )
        z[kind][i] = r
    d.require(
        all(list(z[m]) == list(range(n)) for m in (*v.MODES, "short")), "incomplete"
    )
    ix = [i for i, r in z["short"].items() if s.a.g.eligible(r["actual"])]
    d.require(
        list(z["long"]) == ix and len(ix) == 128 and ix[-1] == n - 1, "quota selection"
    )
    return z, ix


def aggregate(costs, counts):
    return dict(
        total=sum(costs.values()),
        macro=sum(
            a / counts[k] * (0.5 if k.startswith("othello") else 1)
            for k, a in costs.items()
        )
        / 4,
    )


def audit(folder, dest):
    meta = json.loads((folder / "manifest.json").read_text())
    d.require(
        d.digest(s.PANEL) == meta["panel"]
        and meta["plan"] == s.PLAN == d.digest(ROOT / "stream/fixed.md")
        and meta["binary"]
        == "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"
        and meta["source"] == d.digest(Path(s.__file__))
        and meta["policy"] == d.digest(Path(s.j.__file__)),
        "source",
    )
    inv = d.load_assets()
    d.require(meta["checkpoint"] == inv["models"][d.MODELS[meta["model"]]], "model")
    cal = v.calibrate(
        d.OUT / "fusion/bridge/tmpxjpzkr0b/raw.jsonl", meta["calibration"]
    )
    by = {k: [] for k in v.LANES}
    for row in map(json.loads, s.PANEL.read_text().splitlines()):
        by[row["lane"]].append(row)
    work = {m: Counter() for m in (*v.MODES, "short", "long")}
    lanes = {}
    masks = {}
    discrepancy = {}
    counts = {}
    selection = {}
    truth = []
    predicted = {m: [] for m in v.MODES}
    for li, k in enumerate(v.LANES):
        lane = meta["lanes"][k]
        n = lane["arrivals"]
        counts[k] = n
        d.require(
            lane["observer"]
            == inv["observers"]["obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"]
            and lane["eligible"] == 128
            and all(x == 0 for x in lane["remaining"].values()),
            "maturity",
        )
        z, ix = index(v.load_file(folder, meta, k), k, n)
        selection[k] = ix
        raw = by[k]
        gains = []
        losses = {}
        early = 0
        for i, r in z["short"].items():
            a = r["actual"]
            work["short"].update(v.work(a, raw[i]))
            if i in z["long"]:
                h = z["long"][i]["actual"]
                d.require(
                    h["sims_total"] == 160
                    and h["blocks"] == 10
                    and h["work"] == a["work"],
                    "work drift",
                )
                work["long"].update(v.work(h, raw[i]))
                gains.append(v.loss(raw[i], a) - v.loss(raw[i], h))
            else:
                d.require(a["blocks"] < 2, "early")
                early += v.loss(raw[i], a)
        truth.extend(gains)
        short = sum(v.loss(raw[i], z["short"][i]["actual"]) for i in range(n))
        for m in v.MODES:
            records = z[m]
            bought = v.replay(m, records, ix, raw, cal, discrepancy)
            loss = 0
            for i, r in records.items():
                a = r["actual"]
                pre = z["short"][i]["actual"]
                expected = pre
                if i in z["long"]:
                    d.require(
                        r["short"]["seed"] == 4201000 + li * 1000 + i
                        and s.t.same(r["short"], pre),
                        "prefix",
                    )
                    if r["ticket"]["buy"]:
                        expected = z["long"][i]["actual"]
                    predicted[m].append(r["ticket"]["score"])
                else:
                    d.require("ticket" not in r and "short" not in r, "fake ticket")
                d.require(
                    s.t.same(a, expected) and a["work"] == expected["work"], "endpoint"
                )
                loss += v.loss(raw[i], a)
                work[m].update(v.work(a, raw[i]))
            d.require(
                loss == short - sum(g for g, f in zip(gains, bought, strict=True) if f),
                "payoff",
            )
            losses[m] = loss
            masks.setdefault(m, {})[k] = [int(b) for b in bought]
        lanes[k] = dict(
            arrivals=n,
            automatic=n - 128,
            automatic_loss=early,
            regret=losses,
            short=short,
            long=short - sum(gains),
            oracle=short - sum(sorted(gains, reverse=True)[:64]),
            signed_gain=sorted(Counter(gains).items()),
        )
    d.require(all(work[m] == work["alternate"] for m in v.MODES), "unequal compute")
    totals = {
        m: aggregate({k: z["regret"][m] for k, z in lanes.items()}, counts)
        for m in v.MODES
    }
    vectors = {
        "baseline": predicted["reopen"],
        "candidate": predicted["rank"],
        "reference": truth,
    }
    data = dest / (meta["model"] + ".json")
    data.write_text(d.encode(vectors) + "\n")
    return dict(
        manifest=meta,
        lanes=lanes,
        totals=totals,
        work=work,
        oracle=sum(z["oracle"] for z in lanes.values()),
        errors=discrepancy,
        selection=d.fingerprint(selection),
        vectors=d.digest(data),
        masks=masks,
    )


def main(out):
    runs = {}
    for m in s.a.MODELS:
        (p,) = (ROOT / "stream").glob(m + "-*/manifest.json")
        z = audit(p.parent, out)
        runs[m] = z
        print(m, z["totals"], z["work"]["alternate"], "oracle", z["oracle"])
        print(
            [
                (k, r["automatic_loss"], list(r["regret"].values()))
                for k, r in z["lanes"].items()
            ]
        )
    d.require(len({r["selection"] for r in runs.values()}) == 1, "support changed")
    (out / "STREAM.json").write_text(
        json.dumps(
            dict(**d.DEV, source=d.digest(Path(__file__)), runs=runs),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
