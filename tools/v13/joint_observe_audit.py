"""Rebuild outcomes from the raw ledger and enumerate the conditional slope sign law."""

from fractions import Fraction
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

from .dev_replay import OUT, DEV, require, digest

MID = OUT / "mid01"
DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-mid-20270101"


def exact(triples):
    # Multiplication by a common power of two converts every stored float to
    # its exact integer numerator. Only nonconstant pairs need branching.
    require(bool(triples) and any(x != 0 for x, _, _ in triples), "zero design")
    terms = [(Fraction(x), Fraction(a), Fraction(b)) for x, a, b in triples]
    den = max(x.denominator for x, _, _ in terms)
    scaled = []
    for x, a, b in terms:
        require(2 * a in range(-2, 3) and 2 * b in range(-2, 3), "WDL labels")
        scaled.append((int(x * den) * int(2 * a), -int(x * den) * int(2 * b)))
    constant = sum(a for a, b in scaled if a == b)
    sums = [constant]
    for a, b in scaled:
        if a == b:
            continue
        require(len(sums) < 2**20, "enumeration size")
        sums = [s + t for s in sums for t in (a, b)]
    n = len(sums)
    positive = sum(s > 0 for s in sums)
    negative = sum(s < 0 for s in sums)
    net = sum(x * (a - b) for x, a, b in terms)
    denom = sum(x * x for x, _, _ in terms)
    require(Fraction(sum(sums), den * n) == net, "unbiased numerator")
    return dict(
        assignments=n,
        positive=positive,
        negative=negative,
        zero=n - positive - negative,
        full_beta=float(net / denom),
    )


def raw(model, k, positions, certified, mu):
    path = MID / f"follow/cpu/{model}-{k}.jsonl.gz"
    with gzip.open(path, "rt") as handle:
        wins = {(g["i"], g["first"]): g["winner"] for g in map(json.loads, handle)}
    seen = {}
    with (MID / f"roots/cpu/{model}-{k}.jsonl").open() as handle:
        for root in map(json.loads, handle):
            prefix = root["end"]["3"]["actual"]
            if prefix["sims_total"] != 48:
                continue
            i = root["i"]
            scores = []
            for horizon in ("3", "10"):
                action = root["end"][horizon]["actual"]["chosen_idx"]
                scores.append((1 + positions[i]["player"] * wins[i, action]) / 2)
            x = (1 - prefix["root_value"] * prefix["root_value"]) - mu
            seen[i] = (x, scores[0], scores[1], i in certified)
    return seen


def audit(dest):
    report = dest / "OBSERVE.json"
    records = json.loads(report.read_text())
    require(
        all(
            digest(DATA / (key + ".json")) == v for key, v in records["inputs"].items()
        ),
        "pinned reports",
    )
    cal = json.loads(Path(__file__).with_name("jan_ttt.json").read_text())["rows"]
    mu = fmean(1 - r["short"]["root_value"] * r["short"]["root_value"] for r in cal)
    panel = json.loads((MID / "panel/positions.json").read_text())
    proof = json.loads((DATA / "COST_MID.json").read_text())["lanes"]
    src = {
        (model, k): raw(
            model, k, p, {z["i"] for z in proof[k] if z["chosen_idx"] is not None}, mu
        )
        for k, p in panel.items()
        for model in ("Gen2-174", "Combo171")
    }
    totals = 0
    results = {}
    for name, table in records["results"].items():
        p = dest / (name + ".json")
        require(digest(p) == table["trace"], "trace")
        logs = json.loads(p.read_text())
        gen = np.random.Generator(np.random.PCG64(560005))
        examples = {}
        for k in panel:
            source = src["Gen2-174", k]
            ids = [i for i, v in source.items() if not v[3] or name == "base"]
            coins = gen.integers(2, size=len(ids) // 2).tolist()
            require(coins == logs["coins"][k], "coin stream")
            examples[k] = []
            for j, flag in enumerate(coins):
                x, s, t, _ = source[ids[2 * j]]
                _, v, w, _ = source[ids[2 * j + 1]]
                examples[k].append((x, t - s, w - v, flag))
        signs = {}
        for fam, fold in table["folds"].items():
            keep = [
                k
                for k in panel
                if (k != fam and not (fam == "othello" and k.startswith("othello")))
            ]
            require(keep == fold["train"], "family")
            q = [r for k in keep for r in examples[k]]
            beta = sum(2 * x * (a if b else -v) for x, a, v, b in q) / sum(
                x * x for x, *_ in q
            )
            require(
                isclose(beta, fold["fits"]["u"]["beta"][0], abs_tol=1e-13),
                "least squares",
            )
            signs[fam] = exact([t[:3] for t in q])
        review = {}
        for model, orders in logs["decisions"].items():
            review[model] = {}
            for order, lanes in orders.items():
                published = table["models"][model][order]
                scores = {a: 0 for a in published["all"]["arms"]}
                outside = scores.copy()
                expected = Fraction(0)
                for k, d in lanes.items():
                    source = src[model, k]
                    ids = [i for i, v in source.items() if not v[3] or name == "base"]
                    if order == "reverse":
                        ids.reverse()
                    count = len(ids) // 2
                    require(
                        ids == d["indices"] + published["odd"][k]
                        and len(d["indices"]) == 2 * count,
                        "pair identities",
                    )
                    law = signs["othello" if k.startswith("othello") else k]
                    for j in range(count):
                        x, s1, t1, _ = source[ids[2 * j]]
                        _, s2, t2, _ = source[ids[2 * j + 1]]
                        buys = (
                            law["positive"] * int(x >= 0)
                            + law["negative"] * int(x <= 0)
                            + law["zero"]
                        )
                        expected += Fraction(s1 + t2) + Fraction(
                            buys, law["assignments"]
                        ) * Fraction(t1 + s2 - s1 - t2)
                        for arm in scores:
                            flag = d["votes"][arm][j]
                            require(type(flag) is bool, "ticket")
                            z = t1 + s2 if flag else s1 + t2
                            scores[arm] += z
                            if not k.startswith("othello"):
                                outside[arm] += z
                            totals += 1
                for group, s in (("all", scores), ("outside", outside)):
                    require(
                        s
                        == {k: v["score"] for k, v in published[group]["arms"].items()},
                        "independent WDL replay",
                    )
                review[model][order] = dict(
                    expected_mid_u=str(expected),
                    mean=float(expected),
                    gain_over_fair=float(expected) - published["all"]["fair"],
                )
        results[name] = dict(signs=signs, policy=review)
    out = dict(
        **DEV,
        source=digest(Path(__file__)),
        report=digest(report),
        decisions=totals,
        results=results,
    )
    (dest / "OBSERVE_AUDIT.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(totals, results)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
