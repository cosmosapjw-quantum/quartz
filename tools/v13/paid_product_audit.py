"""Audit purchased-CPU masks independently using prefix sums and long doubles."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import json
import numpy as np

from .dev_replay import DEV, OUT, require, digest, fingerprint

ROOT = OUT / "paid01"
HERE = Path(__file__).resolve()
LANES = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
PAIRS = list(combinations(range(8), 2))
VAR = "uncertainty"
METHODS = (VAR, "fixed", "likelihood_product", "reentry_product")
FAMILIES = {
    "othello": LANES[:2],
    "connect4": LANES[2:3],
    "hex": LANES[3:4],
    "gomoku": LANES[4:],
}
LD = np.longdouble


def features(row, z):
    p = dict(z["visit_probs"])
    top, runner = sorted([0.0, *p.values()], reverse=True)[:2]
    k = len(row["legal"])
    bits = (
        z["root_value"] >= 0,
        top >= 0.5,
        sum(v > 0 for v in p.values()) * 2 >= k,
        top == runner,
        p.get(z["chosen_idx"], 0) == top,
        len(row["moves"]) % 2,
        k <= z["sims_total"],
        (top - runner) * k > 1,
    )
    return tuple(2 * int(bits[i]) + int(bits[j]) for i, j in PAIRS)


def uq(row, z, kt):
    require(-1 <= z["root_value"] <= 1, "value")
    return 1 - LD(z["root_value"]) ** 2, kt[np.arange(28), features(row, z)]


def prices(scores, n):
    # V(n,b) = V(n-1,b) + E[(S-c)+] for interior b.
    a = np.sort(np.array(scores, dtype=LD))
    sums = np.concatenate(([LD(0)], np.cumsum(a)))
    v = np.zeros(1, dtype=LD)
    cuts = [None]
    for i in range(1, n + 1):
        c = v[1:] - v[:-1]
        pos = np.searchsorted(a, c)
        new = np.zeros(i + 1, dtype=LD)
        new[-1] = i * sums[-1] / len(a)
        new[1:i] = v[1:] + (sums[-1] - sums[pos] - (len(a) - pos) * c) / len(a)
        cuts.append(c)
        v = new
    return cuts


def replay(pool, cuts, method):
    weight = np.ones(28, dtype=LD) / 28
    out = []
    due = defaultdict(list)
    size = len(pool)
    n = size // 2
    updates = 0
    for i, r in enumerate(pool):
        for signal in due[i]:
            weight *= signal
            weight /= sum(weight)
            updates += 1
            if method == "reentry_product":
                weight += (LD(1) / 28 - weight) / (updates + 1)
        u, p = r["features"]
        x = u if method == VAR else u * sum(weight * p)
        if n in (0, size - i):
            take = n != 0
        else:
            c = cuts[size - i][n - 1]
            take = x > c or (x == c and n * 2 >= size - i)
        out.append("1" if take else "0")
        if take:
            n -= 1
            if method in ("likelihood_product", "reentry_product"):
                due[i - i % 2 + 4].append(p if r["flip"] else 1 - p)
    require(n == 0, "quota")
    return "".join(out)


def load(model, meta, labels, kt):
    rows = []
    for j, k in enumerate(LANES):
        p = ROOT / "replica/records" / (model + "-" + k + ".jsonl")
        lane = meta["models"][model]["lanes"][k]
        require(
            lane["raw"] == digest(p)
            and lane["used_binary"] == meta["binary"]
            and lane["arrivals"] == 256,
            "input",
        )
        require(
            lane["source"] == digest(HERE.with_name("paid_retest.py"))
            and lane["protocol"]
            == digest(
                HERE.parents[2] / "docs/research/quartz-paid-20270101/PREDICT.md"
            ),
            "protocol",
        )
        records = list(map(json.loads, p.read_text().splitlines()))
        cases = [v for v in labels if v["lane"] == k]
        require(len(cases) == len(records) == 256, "size")
        for i, (r, a) in enumerate(zip(records, cases, strict=True)):
            require(i == r["i"] and r["seed"] == 5401000 + j * 1000 + i, "order")
            x, y = r["short"], r["long"]
            w = x["work"]
            require(
                x["keys"] == y["keys"]
                and w == y["work"]
                and w["uniform_rows"] == 0
                and len(x["keys"]) == 1
                and w["requests"] == [w["real_rows"]] == [len(x["keys"][0])]
                and w["graphs"] == [[w["real_rows"], 12]]
                and w["slots"] == 12,
                "key",
            )
            short, long = x["actual"], y["actual"]
            paid = short["sims_total"] == 48
            require(
                short["gpu_blocks"] == long["gpu_blocks"] == 1
                and (
                    short["sims_total"],
                    long["sims_total"],
                    short["blocks"],
                    long["blocks"],
                )
                == ((48, 160, 3, 10) if paid else (16, 16, 1, 1))
                and (paid or short == long),
                "limits",
            )
            v = a["values"]
            s, t = [
                max(v) - v[a["legal"].index(z["chosen_idx"])] for z in (short, long)
            ]
            rows.append(
                dict(
                    key=(k, i),
                    sort=(i, j),
                    features=uq(a, short, kt),
                    paid=paid,
                    s=s,
                    t=t,
                    flip=short["chosen_idx"] != long["chosen_idx"],
                    real=w["real_rows"],
                )
            )
        require(sum(r["paid"] for r in rows[-256:]) == lane["eligible"], "eligibility")
    rows.sort(key=lambda r: r["sort"])
    return rows


def summary(rows, indices, selected, result):
    loss = sum(r["t"] if r["key"] in selected else r["s"] for r in rows)
    require(loss == result["loss"], "regret")
    by = {}
    for k in LANES:
        q = [a for a in rows if a["key"][0] == k]
        e = [a for a in q if a["key"] in indices]
        b = [a for a in e if a["key"] in selected]
        s = sum(a["s"] for a in q)
        g = sum(a["s"] - a["t"] for a in b)
        baseline = Fraction(s) - Fraction(
            len(b) * sum(a["s"] - a["t"] for a in e), len(e)
        )
        by[k] = dict(
            expect=baseline,
            loss=s - g,
            paid=len(b),
            harm=sum(a["s"] < a["t"] for a in b),
            help=sum(a["s"] > a["t"] for a in b),
        )
        a = result["lanes"][k]
        require(
            (len(e), len(b), g) == (a["n"], a["paid"], a["gain"])
            and abs(float(baseline - s + g) - a["within"]) < 1e-10,
            "gain",
        )

    def merge(keys):
        sums = {key: sum(by[k][key] for k in keys) for key in by[LANES[0]]}
        sums["within"] = float(sums["expect"] - sums["loss"])
        sums["expect"] = float(sums["expect"])
        return sums

    d = merge(LANES)
    require(abs(d["within"] - result["within"]) < 1e-10 and d["loss"] == loss, "total")
    return dict(
        total=d,
        families={k: merge(v) for k, v in FAMILIES.items()},
        without_othello=merge(LANES[2:]),
    )


def run():
    dest = ROOT / "replica"
    path = dest / "product.json"
    a = json.loads(path.read_text())
    require(a["source"] == digest(HERE.with_name("paid_product.py")), "source")
    meta = json.loads((dest / "records/manifest.json").read_text())
    meta["unused_probe"] = meta.pop("binary")
    meta["binary"] = meta["baseline"]
    require(
        meta == a["meta"] == json.loads((dest / "endpoints.json").read_text()),
        "endpoints",
    )
    panel = ROOT / "fresh/new/panel.jsonl"
    require(meta["panel"] == digest(panel), "cases")
    labels = list(map(json.loads, panel.read_text().splitlines()))
    src = HERE.with_name("jan_ttt.json")
    require(
        digest(src)
        == "2c2c23b9bd6d8b2358d5d2847d0950c97391aa5296b907e0aa76cafc3a25ac7d",
        "cal",
    )
    cal = json.loads(src.read_text())["rows"]
    counts = np.ones((28, 4, 2), dtype=LD)
    for row in cal:
        changed = int(row["short"]["chosen_idx"] != row["long"]["chosen_idx"])
        for k, cell in enumerate(features(row, row["short"])):
            counts[k, cell, changed] += 2
    kt = counts[:, :, 1] / counts.sum(axis=2)
    table = [uq(r, r["short"], kt) for r in cal]
    ucut = prices([u for u, p in table], 1102)
    pcut = prices([u * sum(p) / 28 for u, p in table], 1102)
    results = {}
    for model in ("Gen2-174", "Combo171"):
        x = a["results"][model]
        rows = load(model, meta, labels, kt)
        eligible = [r for r in rows if r["paid"]]
        require(
            len(eligible) == 1103
            and sum(v["s"] for v in rows) == x["short"]
            and sum(v["t"] for v in rows) == x["long"],
            "endpoints",
        )
        live = eligible[:-1]
        ids = [r["key"] for r in live]
        require(
            x["support"] == fingerprint(ids) and x["n"] == len(ids) == 1102, "support"
        )
        work = dict(
            calls=len(rows),
            rows=sum(v["real"] for v in rows),
            slots=12 * len(rows),
            sims=sum(48 if v["paid"] else 16 for v in rows) + 112 * 551,
        )
        require(work == x["work"], "work")
        d = dict(
            support=fingerprint(ids),
            work=work,
            short_only=eligible[-1]["key"],
            orders={},
        )
        for order, pool in [("forward", live), ("reverse", live[::-1])]:
            out = {}
            z = x["orders"][order]
            require(set(z) == set(METHODS) | {"rank", "reopen"}, "methods")
            for method, obj in z.items():
                mask = obj["mask"]
                require(
                    set(mask) == {"0", "1"}
                    and len(mask) == 1102
                    and mask.count("1") == 551,
                    "quota",
                )
                if method in METHODS:
                    own = replay(pool, ucut if method == VAR else pcut, method)
                    require(
                        own == mask,
                        f"mask {model} {order} {method} {sum(c != d for c, d in zip(own, mask, strict=True))}",
                    )
                selected = {
                    r["key"] for r, b in zip(pool, mask, strict=True) if b == "1"
                }
                out[method] = summary(rows, set(ids), selected, obj)
            d["orders"][order] = out
        results[model] = d
    require(len({z["support"] for z in results.values()}) == 1, "support drift")
    return dict(
        **DEV,
        source=digest(HERE),
        product=digest(path),
        calibration=digest(src),
        mask_recomputed=METHODS,
        mask_scored_only=["rank", "reopen"],
        reference="Use original masks outside Othello, no reallocation. Expected loss uses fixed realized purchases within each retained environment.",
        mantissa_bits=int(np.finfo(LD).nmant + 1),
        results=results,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
