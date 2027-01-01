"""Independent eligible-arrival replay with long-double scores and exact pair laws."""

from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction
import json
import numpy as np
from .dev_replay import DEV, OUT, digest, require, fingerprint
from .paid_product_audit import features, uq, LD

ROOT = OUT / "online01"
DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-online-20270101"
LANES = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
ARMS = ("first", "coin", "u", "reentry")
PINS = {
    "stream": "714ee00b139a7d8e8ff6a526083f7564418b7e2e5d5bd1c0ba6944ba73ed70fc",
    "endpoints": "c147ea197626b7f80e08daeb3534f50748d3804b6fdf03a780466ad9dd76e7ed",
    "panel": "5d2c42ef00aefe33d305c252944a196038ed3af6585f88c8102ebcaf33acf2a3",
    "ttt": "2c2c23b9bd6d8b2358d5d2847d0950c97391aa5296b907e0aa76cafc3a25ac7d",
    "manifest": "66871bb736cf5a0b4471e77e5b29dd6707010edc7a50a27c83e7dc908a30bc38",
}


def calibration():
    src = Path(__file__).with_name("jan_ttt.json")
    require(digest(src) == PINS["ttt"], "calibration")
    rows = json.loads(src.read_text())["rows"]
    counts = np.ones((28, 4, 2), dtype=LD)
    for x in rows:
        flip = int(x["short"]["chosen_idx"] != x["long"]["chosen_idx"])
        for k, c in enumerate(features(x, x["short"])):
            counts[k, c, flip] += 2
    p = counts[:, :, 1] / counts.sum(axis=2)
    require(len(rows) == 84, "ttt")
    obs = [uq(x, x["short"], p) for x in rows]
    return p, sum(u for u, q in obs) / 84, sum(u * sum(q) for u, q in obs) / (84 * 28)


def path_rows(model, source, meta, new):
    records = {}
    for index, k in enumerate(LANES):
        desc = meta["models"][model]["lanes"][k]
        f = ROOT / "endpoints/records" / (model + "-" + k + ".jsonl")
        require(
            desc["raw"] == digest(f) and desc["used_binary"] == source["baseline"],
            "files",
        )
        z = list(map(json.loads, f.read_text().splitlines()))
        q = [x for x in new if x["lane"] == k]
        require(len(z) == len(q) == 256, "size")
        for i, (game, row) in enumerate(zip(q, z, strict=True)):
            require(
                row["i"] == i and row["seed"] == 5501000 + 1000 * index + i, "identity"
            )
            s, t = row["short"], row["long"]
            w = s["work"]
            n = len(s["keys"][0])
            require(
                len(s["keys"]) == 1
                and s["keys"] == t["keys"]
                and w
                == t["work"]
                == dict(
                    real_rows=n,
                    uniform_rows=0,
                    slots=12,
                    requests=[n],
                    graphs=[[n, 12]],
                ),
                "key",
            )
            x, y = s["actual"], t["actual"]
            require(
                x["gpu_blocks"] == y["gpu_blocks"] == 1
                and (x["sims_total"], y["sims_total"]) in ((16, 16), (48, 160))
                and (x["sims_total"] == 48 or x == y),
                "horizon",
            )
            val = dict(zip(game["legal"], game["values"], strict=True))
            require(
                len(val) == len(game["legal"]) and set(val.values()) <= {-1, 0, 1},
                "values",
            )
            start, end = [max(val.values()) - val[q["chosen_idx"]] for q in [x, y]]
            records[k, i] = dict(
                lane=k,
                ix=i,
                seed=row["seed"],
                features=game,
                base=s,
                long=t,
                s=start,
                g=start - end,
                real=n,
                live=x["sims_total"] == 48,
            )
        require(
            sum(records[k, i]["live"] for i in range(256)) == desc["eligible"], "count"
        )
    return records


def policies(stream, cal):
    # No length or next sample is available. Only a purchased action can affect later scores.
    kt, cut, combo = cal
    w = np.ones(28, dtype=LD) / 28
    due = defaultdict(list)
    rng = np.random.default_rng(550005)
    pending = {}
    updates = 0
    for i, r in enumerate(stream):
        for factor in due.pop(i, []):
            w *= factor
            w /= w.sum()
            updates += 1
            w += (LD(1) / 28 - w) / (updates + 1)
        x = r["base"]["actual"]
        u, p = uq(r["features"], x, kt)
        v = u * sum(p * w)
        if not i % 2:
            flags = dict(
                first=True,
                coin=bool(rng.integers(2)),
                u=bool(u >= cut),
                reentry=bool(v >= combo),
            )
        else:
            flags = {k: not b for k, b in pending.items()}
        tx = {
            k: dict(
                b=int(not i % 2 or flags[k]),
                i=i,
                observed=updates if k == "reentry" else 0,
                score=float(v if k == "reentry" else u),
                cut=float(combo if k == "reentry" else cut),
                buy=flags[k],
            )
            for k in ARMS
        }
        yield tx
        if flags["reentry"]:
            changed = x["chosen_idx"] != r["long"]["actual"]["chosen_idx"]
            due[i - i % 2 + 4].append(p if changed else 1 - p)
        pending = flags


def check(model, rows, meta, cal):
    log = ROOT / "stream/records" / (model + ".jsonl")
    require(digest(log) == meta["models"][model]["raw"], "raw")
    tags = policies((x for x in rows if x["live"]), cal)
    err = 0
    work = {k: Counter() for k in ARMS}
    for r, z in zip(rows, map(json.loads, log.read_text().splitlines()), strict=True):
        require(
            (r["lane"], r["ix"]) == (z["k"], z["i"]) and set(z["rows"]) == set(ARMS),
            "order",
        )
        tag = next(tags) if r["live"] else None
        for k, x in z["rows"].items():
            buy = False
            if tag is None:
                require(x["prefix"] is x["ticket"] is None, "unexpected")
            else:
                require(
                    x["prefix"] == dict(r["base"]["actual"], seed=r["seed"]), "prefix"
                )
                a, b = x["ticket"], tag[k]
                require(
                    set(a) == set(b)
                    and all(a[key] == b[key] for key in ("i", "b", "buy", "observed")),
                    "ticket",
                )
                buy = b["buy"]
                err = max(err, abs(a["score"] - b["score"]), abs(a["cut"] - b["cut"]))
            bound = r["long"] if buy else r["base"]
            require(
                all(x[q] == bound[q] for q in ("actual", "work", "keys")),
                "action or inputs",
            )
            work[k].update(
                calls=1,
                slots=12,
                rows=r["real"],
                sims=x["actual"]["sims_total"],
                buy=int(buy),
                regret=r["s"] - buy * r["g"],
            )
    require(err < 1e-12 and next(tags, None) is None, "replay")
    return work, err


def random_law(diffs):
    # Sum of independent equiprobable ±d equals twice the saved regret.
    freq = Counter({0: 1})
    for d in diffs:
        if not d:
            continue
        nxt = Counter()
        for g, n in freq.items():
            nxt[g + d] += n
            nxt[g - d] += n
        freq = nxt
    den = 2 ** sum(x != 0 for x in diffs)
    require(
        sum(freq.values()) == den
        and sum(t * v for t, v in freq.items()) == 0
        and sum(t * t * v for t, v in freq.items()) == den * sum(d * d for d in diffs),
        "moments",
    )
    return freq, den


def contrast(active, cal):
    tags = list(policies(iter(active), cal))
    complete = len(active) // 2 * 2
    paired = active[:complete]
    last = active[-1] if len(active) % 2 else None
    base = sum(x["s"] for x in paired)
    g = [x["g"] for x in paired]
    fair = base - sum(g) / 2
    diffs = [a - b for a, b in zip(g[::2], g[1::2], strict=True)]
    mass, den = random_law(diffs)
    output = {}
    for mode in ARMS:
        pick = [t[mode]["buy"] for t in tags]
        first = pick[:complete:2]
        require(all(pick[i] != pick[i + 1] for i in range(0, complete, 2)), "right")
        gain = sum(x for x, t in zip(g, pick[:complete], strict=True) if t)
        signed = [(1 if b else -1) * d for b, d in zip(first, diffs, strict=True)]
        require(sum(signed) == 2 * (fair - base + gain), "pair identity")
        saved = [
            (int(t) - 0.5) * x["g"]
            for x, t in zip(paired, pick[:complete], strict=True)
        ]
        no_o = [
            z for z, x in zip(saved, paired, strict=True) if x["lane"] not in LANES[:2]
        ]
        both = [
            d / 2
            for i, d in enumerate(signed)
            if all(x["lane"] not in LANES[:2] for x in paired[2 * i : 2 * i + 2])
        ]
        odd = (last["s"] - pick[-1] * last["g"]) if last else 0
        output[mode] = dict(
            regret=base - gain,
            fair_match_or_better=str(
                Fraction(
                    sum(num for score, num in mass.items() if score >= sum(signed)), den
                )
            ),
            advantage=fair - base + gain,
            first_purchases=sum(first),
            first_contribution=sum(saved[::2]),
            second_contribution=sum(saved[1::2]),
            first_gain=sum(q for q, b in zip(g[::2], first, strict=True) if b),
            second_gain=sum(q for q, b in zip(g[1::2], first, strict=True) if not b),
            wins=sum(x > 0 for x in signed),
            losses=sum(x < 0 for x in signed),
            ties=signed.count(0),
            no_othello_contribution=sum(no_o),
            non_othello_pairs=len(both),
            non_othello_pair_advantage=sum(both),
            odd_buy=int(bool(last) and pick[-1]),
            odd_loss=odd,
        )
    return dict(
        n=len(active),
        pairs=complete // 2,
        short=base,
        first=base - sum(g[::2]),
        second=base - sum(g[1::2]),
        fair=fair,
        variance=sum(x * x for x in diffs) / 4,
        oracle=base - sum(max(g[i : i + 2]) for i in range(0, complete, 2)),
        odd=None if not last else [last["lane"], last["ix"], last["s"], last["g"]],
        methods=output,
    )


def run():
    stream = ROOT / "stream/records/manifest.json"
    endpoints = ROOT / "endpoints/records/manifest.json"
    label = ROOT / "new/data/panel.jsonl"
    require(
        digest(stream) == digest(DOC / "STREAM.json") == PINS["stream"]
        and digest(endpoints) == PINS["manifest"]
        and digest(DOC / "ENDPOINTS.json") == PINS["endpoints"],
        "archives",
    )
    raw = json.loads(endpoints.read_text())
    e = json.loads((DOC / "ENDPOINTS.json").read_text())
    m = json.loads(stream.read_text())
    require(
        e["live"] == PINS["stream"]
        and e["baseline"] == e["binary"] == m["baseline"]
        and e["models"] == raw["models"]
        and e["panel"] == m["panel"] == digest(label) == PINS["panel"],
        "source",
    )
    panel = list(map(json.loads, label.read_text().splitlines()))
    require(
        len(panel) == 1280 and set(m["models"]) == {"Gen2-174", "Combo171"},
        "panel or models",
    )
    cal = calibration()
    out = {}
    for model, data in m["models"].items():
        require(data["checkpoint"] == e["models"][model]["checkpoint"], "model")
        bank = path_rows(model, m, e, panel)
        rows = list(
            sorted(bank.values(), key=lambda x: (x["ix"], LANES.index(x["lane"])))
        )
        work, error = check(model, rows, m, cal)
        active = [x for x in rows if x["live"]]
        automatic = sum(x["s"] for x in rows if not x["live"])
        main = contrast(active, cal)
        for k, z in main["methods"].items():
            require(
                z["regret"] + z["odd_loss"] + automatic == work[k]["regret"]
                and work[k]["buy"] == main["pairs"] + z["odd_buy"]
                and work[k]["sims"]
                == len(active) * 48
                + (len(rows) - len(active)) * 16
                + work[k]["buy"] * 112,
                "work",
            )
        shifts = {}
        for i in range(1, 5):
            order = LANES[i:] + LANES[:i]
            shifts[order[0]] = contrast(
                sorted(active, key=lambda x: (x["ix"], order.index(x["lane"]))), cal
            )
        out[model] = dict(
            work=work,
            max_error=error,
            automatic_loss=automatic,
            support=fingerprint([(x["lane"], x["ix"]) for x in active]),
            forward=main,
            reverse=contrast(active[::-1], cal),
            rotations=shifts,
            removed_then_repaired=contrast(
                [x for x in active if x["lane"] not in LANES[:2]], cal
            ),
        )
    require(len({x["support"] for x in out.values()}) == 1, "support")
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        basis=digest(Path(__file__).with_name("paid_product_audit.py")),
        pins=PINS,
        threshold=[float(cal[1]), float(cal[2])],
        results=out,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
