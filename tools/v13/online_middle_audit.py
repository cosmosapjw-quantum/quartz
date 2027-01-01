"""Pairwise equal-work spreading audit. Independent U recurrence against actual online choices."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import sys
from statistics import mean
from . import online_middle as a, online_verify as z, paid_cpu as c
from .dev_replay import require, digest, fingerprint, DEV
from .online_stream import inputs

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-online-20270101"
PINS = {
    "STREAM": "714ee00b139a7d8e8ff6a526083f7564418b7e2e5d5bd1c0ba6944ba73ed70fc",
    "ENDPOINTS": "c147ea197626b7f80e08daeb3534f50748d3804b6fdf03a780466ad9dd76e7ed",
    "AUDIT": "f8262a4963cab68ffe5127835c6c6b48816a35fd576ddefb223489825da203e9",
}
PLAN = "240a8b9fe3e2c9fbfb7c156e7cb8f73a16dddaaaffef0f51a5076c0c88988d09"


def pair(x, y, b):
    require(len(x) == len(y) == 4 and all(q in (0, 1, 2) for q in (*x, *y)), "values")
    p = x[1] + y[2]
    q = x[2] + y[1]
    return dict(
        u=x[3] + y[0] if b else x[0] + y[3],
        early96=p,
        early112=q,
        mean=(p + q) / 2,
        adapt112=q if b else p,
        oracle=min(p, q),
        fair_edge=(x[0] + x[3] + y[0] + y[3]) / 2,
    )


def split(rows):
    require(len(rows) % 2 == 1, "singleton")
    return list(zip(rows[:-1:2], rows[1::2], strict=True)), rows[-1]


def relaxed(items):
    require(len(items) % 2 == 0 and len(items) > 0, "balanced support")
    savings = sorted((v[1] - v[2] for v in items), reverse=True)
    baseline = sum(v[1] for v in items)
    floor = sum(min(v[1], v[2]) for v in items)
    best = baseline - sum(savings[: len(items) // 2])
    require(floor <= best, "relaxation")
    return dict(
        all96=baseline,
        all112=baseline - sum(savings),
        unconstrained=floor,
        balanced=best,
        gains=sorted(Counter(savings).items()),
    )


def tally(live, forward, threshold):
    pairs, odd = split(live)
    totals = Counter()
    lanes = {k: Counter() for k in c.LANES}
    mass = {0: 1}
    for left, right in pairs:
        grant = 1 - left["q"] ** 2 >= threshold
        if forward:
            require(grant is left["buy"] and grant is not right["buy"], "live pair")
        x, y = left["values"], right["values"]
        row = pair(x, y, grant)
        totals.update(row)
        totals.update(
            wins=int(row["u"] < row["mean"]),
            losses=int(row["u"] > row["mean"]),
            ties=int(row["u"] == row["mean"]),
        )
        for rec, action in ((left, grant), (right, not grant)):
            val = rec["values"]
            lanes[rec["lane"]].update(
                u=val[3] if action else val[0], mean=(val[1] + val[2]) / 2
            )
        new = Counter()
        for old, count in mass.items():
            for k in ("early96", "early112"):
                new[old + row[k]] += count
        mass = new
    require(
        sum(mass.values()) == 2 ** len(pairs)
        and sum(i * w for i, w in mass.items()) / sum(mass.values()) == totals["mean"],
        "law",
    )
    exact = Fraction(
        sum(w for i, w in mass.items() if i <= totals["u"]), sum(mass.values())
    )
    return dict(
        pairs=len(pairs),
        relaxed=relaxed([x["values"] for x in live[:-1]]),
        odd=[odd["lane"], odd["i"], odd["values"][0]],
        totals=totals,
        lanes=lanes,
        spread_at_most_u=str(exact),
        lowest=min(mass),
        highest=max(mass),
    )


def trial(m, root, info, refs, threshold):
    live = z.ROOT / "stream/records" / (m + ".jsonl")
    model = info["models"][m]
    controls = refs["ENDPOINTS"]["models"][m]
    orig = refs["STREAM"]["models"][m]
    require(
        digest(live) == orig["raw"]
        and model["checkpoint"] == controls["checkpoint"] == orig["checkpoint"],
        "weights",
    )
    panel = list(map(json.loads, z.PANEL.read_text().splitlines()))
    bank = {}
    for lane in c.LANES:
        rows = []
        for path, meta in [(z.ROOT / "endpoints", controls), (root, model)]:
            file = path / "records" / (m + "-" + lane + ".jsonl")
            k = meta["lanes"][lane]
            require(
                digest(file) == k["raw"]
                and k["used_binary"] == a.p.BASE
                and k["observer"] == controls["lanes"][lane]["observer"],
                "records",
            )
            rows.append(list(map(json.loads, file.read_text().splitlines())))
        bank[lane] = list(
            zip([x for x in panel if x["lane"] == lane], *rows, strict=True)
        )
        require(model["lanes"][lane]["source"] == digest(Path(a.__file__)), "driver")
    active = []
    cost = Counter()
    auto = Counter()
    for (k, q), actual in zip(
        inputs(), map(json.loads, live.read_text().splitlines()), strict=True
    ):
        case, e, h = bank[k][q["i"]]
        require(
            actual["k"] == k
            and actual["i"] == q["i"] == e["i"] == h["i"]
            and q["seed"] == e["seed"] == h["seed"]
            and q["moves"] == case["moves"],
            "seed",
        )
        ends = [e["short"], h["short"], h["long"], e["long"]]
        w = ends[0]["work"]
        require(
            all(
                x["keys"] == ends[0]["keys"]
                and x["work"] == w
                and x["actual"]["gpu_blocks"] == 1
                for x in ends
            )
            and w["requests"] == [w["real_rows"]]
            and w["uniform_rows"] == 0,
            "GPU work",
        )
        cost.update(calls=1, rows=w["real_rows"], slots=w["slots"])
        z1 = actual["rows"]["u"]
        paid = z1["ticket"] and z1["ticket"]["buy"]
        chosen = ends[3 if paid else 0]
        require(
            all(z1[t] == chosen[t] for t in ("keys", "actual", "work")), "live result"
        )
        v = dict(zip(case["legal"], case["values"], strict=True))
        values = [max(v.values()) - v[t["actual"]["chosen_idx"]] for t in ends]
        visits = [x["actual"]["sims_total"] for x in ends]
        if visits == [16] * 4:
            require(
                z1["ticket"] is None
                and all(t["actual"] == ends[0]["actual"] for t in ends),
                "automatic",
            )
            auto.update(n=1, regret=values[0])
        else:
            require(
                visits == [48, 96, 112, 160]
                and z1["prefix"] == dict(**ends[0]["actual"], seed=q["seed"]),
                "horizons",
            )
            active.append(
                dict(
                    lane=k,
                    i=q["i"],
                    q=ends[0]["actual"]["root_value"],
                    values=values,
                    buy=paid,
                )
            )
    support = fingerprint([(r["lane"], r["i"]) for r in active])
    prior = refs["AUDIT"]["results"][m]
    require(
        len(active) == 1121 and auto["n"] == 159 and support == prior["support"],
        "support",
    )
    cost.update(sims=16 * auto["n"] + 48 + 208 * (len(active) // 2))
    orders = {}
    for key, step in [("forward", 1), ("reverse", -1)]:
        out = tally(active[::step], step == 1, threshold)
        pre = prior[key]
        require(
            out["totals"]["u"] == pre["methods"]["u"]["regret"]
            and out["totals"]["fair_edge"] == pre["fair"]
            and out["odd"] == pre["odd"][:3],
            "previous",
        )
        require(
            out["relaxed"]["balanced"] <= out["totals"]["oracle"] == out["lowest"],
            "lower bound",
        )
        require(48 + 160 == 96 + 112 and out["pairs"] == 560, "equal allocation")
        singleton = active[::step][-1]
        buy = 1 - singleton["q"] ** 2 >= threshold
        require(
            buy == bool(pre["methods"]["u"]["odd_buy"])
            and (step == -1 or singleton["buy"] is buy),
            "singleton",
        )
        out["complete_sims"] = out["pairs"] * 208
        out["odd_forced_short"] = dict(
            visits=48,
            sims=cost["sims"],
            regret=out["totals"]["u"] + auto["regret"] + singleton["values"][0],
        )
        out["u_original"] = dict(
            live=step == 1,
            bought=out["pairs"] + int(buy),
            odd_buy=int(buy),
            extra_visits=112 * int(buy),
            sims=cost["sims"] + 112 * int(buy),
            regret=out["totals"]["u"]
            + auto["regret"]
            + singleton["values"][3 if buy else 0],
        )
        orders[key] = out
    return dict(work=cost, automatic=auto, support=support, orders=orders)


def audit(root):
    require(
        digest(z.PANEL) == z.PIN and digest(root / "protocol.txt") == PLAN, "protocol"
    )
    require(all(digest(DOC / (k + ".json")) == v for k, v in PINS.items()), "pins")
    refs = {k: json.loads((DOC / (k + ".json")).read_text()) for k in PINS}
    info = json.loads((root / "middle.json").read_text())
    require(
        info["live"] == PINS["STREAM"]
        and info["panel"] == z.PIN
        and info["binary"] == refs["ENDPOINTS"]["binary"],
        "manifest",
    )
    threshold = mean(c.uncertainty(t["short"]) for t in c.calibration())
    return dict(
        **DEV,
        post_hoc=True,
        pins=PINS,
        meta=info,
        source=digest(Path(__file__)),
        threshold=threshold,
        protocol=PLAN,
        results={m: trial(m, root, info, refs, threshold) for m in c.MODELS},
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
