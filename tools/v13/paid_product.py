"""Fixed, likelihood and re-entry estimates of the product score on fresh paired data."""

from collections import Counter, deque
from pathlib import Path
import json
import sys
from . import paid_retest as r, paid_cpu as c
from .dev_replay import require, DEV, digest, fingerprint

j = c.j
v = j.v
COMBINED = ("fixed", "likelihood_product", "reentry_product")
MODES = ("uncertainty", "rank", "reopen", *COMBINED)
FIELDS = ("sims_total", "root_value", "visit_probs", "chosen_idx")


def product(mode, cal, rows, query):
    n = len(rows)
    require(mode in COMBINED and n > 0 and n % 2 == 0, "arm")
    bank = v.Gain()
    for a in cal:
        bank.release(v.features(a), v.changed(a), v.delta(a))

    def score(a, p):
        return c.uncertainty(a["short"]) * float(bank.w @ p)

    law = tuple(score(a, bank.forecast(v.features(a))) for a in cal)
    cut = j.table(law, n, False)[0]
    tickets = []
    b = n // 2
    waiting = deque()
    for i, row in enumerate(rows):
        require(
            set(row) == {"short", "moves", "legal"}
            and set(row["short"]) == set(FIELDS)
            and row["short"]["sims_total"] == 48,
            "prefix",
        )
        while waiting and waiting[0][0] <= i:
            _, quote, flip = waiting.popleft()
            if mode == "likelihood_product":
                bank.w *= quote if flip else 1 - quote
                bank.w /= bank.w.sum()
                bank.n += 1
            else:
                bank.update(quote, flip)
        q = bank.forecast(v.features(row))
        s = score(row, q)
        flag = j.buy(n - i, b, s, cut)
        tickets.append(dict(i=i, b=b, buy=bool(flag), score=s, observed=bank.n))
        if flag:
            b -= 1
            a = query(i)
            require(a in row["legal"], "feedback")
            if mode != "fixed":
                waiting.append((2 * (i // 2 + 2), q, a != row["short"]["chosen_idx"]))
    require(b == 0, "quota")
    return tickets


def select(flags):
    target = [i for i, x in enumerate(flags) if x]
    return set(target[: len(target) // 2 * 2])


def load(root, m, meta, panel):
    rows = []
    for k in c.LANES:
        path = root / "records" / (m + "-" + k + ".jsonl")
        lane = meta["models"][m]["lanes"][k]
        require(
            digest(path) == lane["raw"]
            and lane["used_binary"] == r.p.BASE
            and lane["protocol"] == digest(r.PROTOCOL)
            and lane["source"] == digest(Path(r.__file__)),
            "binding",
        )
        log = map(json.loads, path.read_text().splitlines())
        for i, (a, z) in enumerate(
            zip([x for x in panel if x["lane"] == k], log, strict=True)
        ):
            require(
                i == z["i"] and z["seed"] == 5401000 + 1000 * r.p.LANES.index(k) + i,
                "seed",
            )
            left, right = z["short"], z["long"]
            w = left["work"]
            require(
                w == right["work"]
                and left["keys"] == right["keys"]
                and w["uniform_rows"] == 0
                and w["requests"] == [w["real_rows"]]
                and len(left["keys"][0]) == w["real_rows"],
                "work",
            )
            x, y = left["actual"], right["actual"]
            require(
                (x["sims_total"], y["sims_total"]) in [(48, 160), (16, 16)]
                and (x["sims_total"] == 48 or x == y),
                "branch",
            )
            values = dict(zip(a["legal"], a["values"], strict=True))
            s, t = [max(values.values()) - values[o["chosen_idx"]] for o in (x, y)]
            row = dict(
                moves=a["moves"],
                legal=a["legal"],
                short={field: x[field] for field in FIELDS},
            )
            rows.append(
                dict(i=i, lane=k, obs=row, s=s, t=t, action=y["chosen_idx"], work=w)
            )
    require(len(rows) == 1280, "panel")
    return sorted(rows, key=lambda a: (a["i"], c.LANES.index(a["lane"])))


def study(rows, cal):
    ix = select([x["obs"]["short"]["sims_total"] == 48 for x in rows])
    live = [x for i, x in enumerate(rows) if i in ix]
    n = len(live)
    gains = [x["s"] - x["t"] for x in live]
    start = sum(x["s"] for x in rows)
    ref = c.reference(gains, start)
    work = dict(
        calls=len(rows),
        rows=sum(x["work"]["real_rows"] for x in rows),
        slots=sum(x["work"]["slots"] for x in rows),
        sims=sum(x["obs"]["short"]["sims_total"] for x in rows) + 112 * (n // 2),
    )
    ans = dict(
        n=n,
        short=start,
        all_eligible=start - sum(gains),
        long=sum(x["t"] for x in rows),
        hist=sorted(Counter(gains).items()),
        uniform=ref["expect"],
        work=work,
        support=fingerprint([(a["lane"], a["i"]) for a in live]),
        orders={},
    )
    for key, pool in (("forward", live), ("reverse", live[::-1])):
        z = {}
        for mode in MODES:
            fun = product if mode in COMBINED else c.allocate
            tx = fun(mode, cal, [x["obs"] for x in pool], lambda i: pool[i]["action"])
            chosen = [x for x, t in zip(pool, tx, strict=True) if t["buy"]]
            require(len(chosen) == n // 2, "quota")
            lane = {}
            for k in c.LANES:
                q = [x for x in pool if x["lane"] == k]
                b = [x for x in chosen if x["lane"] == k]
                observed = sum(x["s"] - x["t"] for x in b)
                lane[k] = dict(
                    n=len(q),
                    paid=len(b),
                    gain=observed,
                    within=observed - sum(x["s"] - x["t"] for x in q) * len(b) / len(q),
                )
            loss = start - sum(x["gain"] for x in lane.values())
            z[mode] = dict(
                loss=loss,
                within=sum(x["within"] for x in lane.values()),
                lanes=lane,
                mask="".join(str(int(t["buy"])) for t in tx),
                tickets=fingerprint(tx),
            )
        ans["orders"][key] = z
    return ans


def run(root):
    meta = json.loads((root / "endpoints.json").read_text())
    require(
        meta["panel"] == r.PIN == digest(r.PANEL) and meta["binary"] == r.p.BASE,
        "manifest",
    )
    panel = list(map(json.loads, r.PANEL.read_text().splitlines()))
    results = {m: study(load(root, m, meta, panel), c.calibration()) for m in c.MODELS}
    require(len({a["support"] for a in results.values()}) == 1, "support")
    return dict(**DEV, source=digest(Path(__file__)), meta=meta, results=results)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
