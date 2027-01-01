"""Read after a stream closes. Score complete pairs and retain all odd costs."""

import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from . import (
    online_model as net,
    online_policy as policy,
    online_stream as stream,
    online_verify as z,
)
from .paid_product import FIELDS, c, DEV, digest, require
from .dev_replay import fingerprint


def paired(gains, selected):
    require(len(gains) == len(selected) and len(gains) % 2 == 0, "pairs")
    effect = uniform = bound = 0.0
    for i in range(0, len(gains), 2):
        a, b = gains[i : i + 2]
        x, y = selected[i : i + 2]
        require(x in (0, 1) and y == 1 - x, "rights")
        effect += (2 * x - 1) * (a - b) / 2
        uniform += (a + b) / 2
        bound += abs(a - b) / 2
    return effect, uniform, bound


def summarize(rows, bits):
    active = [x for x in rows if x["active"]]
    require(len(bits) == len(active), "length")
    n = len(bits) // 2 * 2
    gains = [a["s"] - a["t"] for a in active]
    delta, mean, ceiling = paired(gains[:n], bits[:n])
    start = sum(x["s"] for x in rows)
    odd = 0 if n == len(bits) else bits[-1] * gains[-1]
    loss = start - sum(x * g for x, g in zip(bits, gains, strict=True))
    require(start - mean - delta - odd == loss, "difference")
    omit = active[-1]["s"] if len(bits) % 2 else 0
    total = {k: sum(a["s"] for a in rows if a["lane"] == k) for k in c.LANES}
    for row, g, b in zip(active, gains, bits, strict=True):
        total[row["lane"]] -= g * b
    require(sum(total.values()) == loss, "lane")
    work = dict(
        calls=len(rows),
        rows=sum(a["work"]["real_rows"] for a in rows),
        slots=sum(a["work"]["slots"] for a in rows),
        sims=16 * (len(rows) - len(bits)) + 48 * len(bits) + 112 * sum(bits),
    )
    return dict(
        loss=loss,
        completed=loss + odd - omit,
        uniform=start - mean - omit,
        margin=delta,
        ceiling=ceiling,
        odd=int(bits[-1]) if n != len(bits) else None,
        odd_gain=odd,
        paid=sum(bits),
        work=work,
        lane=total,
        mask="".join(str(int(x)) for x in bits),
    )


def load(model):
    base = z.ROOT
    live = base / "stream/records"
    controls = base / "endpoints"
    a = json.loads((live / "manifest.json").read_text())
    b = json.loads((controls / "endpoints.json").read_text())
    require(
        a["panel"] == b["panel"] == z.PIN == digest(z.PANEL)
        and b["live"] == digest(live / "manifest.json")
        and b["binary"] == a["baseline"]
        and b["models"][model]["checkpoint"] == a["models"][model]["checkpoint"],
        "identity",
    )
    path = live / (model + ".jsonl")
    require(a["models"][model]["raw"] == digest(path), "live drift")
    cases = list(map(json.loads, z.PANEL.read_text().splitlines()))
    refs = {}
    for k in c.LANES:
        fn = controls / "records" / (model + "-" + k + ".jsonl")
        require(digest(fn) == b["models"][model]["lanes"][k]["raw"], "control drift")
        refs[k] = list(
            zip(
                [q for q in cases if q["lane"] == k],
                map(json.loads, fn.read_text().splitlines()),
                strict=True,
            )
        )
    rows = []
    for rec, (k, x) in zip(
        map(json.loads, path.read_text().splitlines()), stream.inputs(), strict=True
    ):
        case, pair = refs[k][x["i"]]
        require(
            rec["k"] == k
            and rec["i"] == x["i"] == pair["i"]
            and pair["seed"] == x["seed"]
            and set(rec["rows"]) == set(stream.MODES),
            "alignment",
        )
        pre = pair["short"]["actual"]
        end = pair["long"]["actual"]
        active = pre["sims_total"] == 48
        require(
            (pre["sims_total"], end["sims_total"]) in ((16, 16), (48, 160))
            and (active or pre == end),
            "duration",
        )
        for item in rec["rows"].values():
            ticket = item["ticket"]
            require(
                active == (ticket is not None)
                and item["prefix"] == (dict(**pre, seed=x["seed"]) if active else None),
                "prefix",
            )
            ref = pair["long" if ticket and ticket["buy"] else "short"]
            require(
                all(item[key] == ref[key] for key in ("actual", "keys", "work")),
                "endpoint",
            )
        values = dict(zip(case["legal"], case["values"], strict=True))
        s, t = [max(values.values()) - values[a["chosen_idx"]] for a in (pre, end)]
        obs = dict(
            moves=case["moves"], legal=case["legal"], short={f: pre[f] for f in FIELDS}
        )
        rows.append(
            dict(
                i=x["i"],
                lane=k,
                active=active,
                s=s,
                t=t,
                obs=obs,
                action=end["chosen_idx"],
                live=rec["rows"],
                work=pair["short"]["work"],
            )
        )
    require(len(rows) == 1280, "rows")
    return rows


def fit_scores(rows):
    scores = {name: np.zeros(len(rows)) for name in net.MODES}
    cuts = {name: np.zeros(len(rows)) for name in net.MODES}
    for f in sorted(set(map(net.g.family, c.LANES))):
        idx = [i for i, x in enumerate(rows) if net.g.family(x["lane"]) == f]
        values, price = net.predict(z.ROOT / "train", f, [rows[i]["obs"] for i in idx])
        for name in net.MODES:
            scores[name][idx] = values[name]
            cuts[name][idx] = price[name]
    return scores, cuts


def run(m, folder):
    rows = load(m)
    live = [x for x in rows if x["active"]]
    gain = [x["s"] - x["t"] for x in live]
    scores, cuts = fit_scores(live)
    path = folder / (m + ".json")
    path.write_text(
        json.dumps(
            dict(reference=gain, **{n: t.tolist() for n, t in scores.items()}),
            allow_nan=False,
        )
    )
    ans = dict(
        n=len(live),
        support=fingerprint([(a["lane"], a["i"]) for a in live]),
        short=sum(a["s"] for a in rows),
        long=sum(a["t"] for a in rows),
        gain=sorted(Counter(gain).items()),
        vectors=digest(path),
        orders={},
    )
    for order, step in (("forward", 1), ("reverse", -1)):
        data = {}
        for mode in policy.MODES:
            ctrl = policy.Pair(mode)
            flags = []
            for x in live[::step]:
                a = ctrl.request(x["obs"])
                if step == 1 and mode in stream.MODES:
                    require(x["live"][mode]["ticket"] == a, "ticket")
                ctrl.finish(
                    x["action"] if a["buy"] else x["obs"]["short"]["chosen_idx"]
                )
                flags.append(a["buy"])
            data[mode] = summarize(rows[::step], flags)
        for mode in net.MODES:
            bits = []
            for i, (s, t) in enumerate(
                zip(scores[mode][::step], cuts[mode][::step], strict=True)
            ):
                bits.append(bool(s >= t) if i % 2 == 0 else not bits[-1])
            data[mode] = summarize(rows[::step], bits)
        ans["orders"][order] = data
    return ans


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = {m: run(m, folder) for m in c.MODELS}
    require(len({x["support"] for x in results.values()}) == 1, "opportunities")
    (folder / "score.json").write_text(
        json.dumps(
            dict(**DEV, source=digest(Path(__file__)), results=results), indent=2
        )
        + "\n"
    )
