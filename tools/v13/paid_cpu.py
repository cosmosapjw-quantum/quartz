"""Post-hoc pooled CPU allocation on paired short and long search logs."""

import json
from pathlib import Path
from collections import Counter
from statistics import mean
import sys

from . import jan_rank as j
from .jan_replica import Likelihood
from .jan_conditional import law
from .dev_replay import DEV, GAMES, OUT, require, digest, encode, fingerprint

POLICIES = (*j.MODES, "likelihood", "uncertainty")
MODELS = ("Gen2-174", "Combo171")
LANES = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
ROOT = OUT / "paid01"
CAL = Path(__file__).with_name("jan_ttt.json")
PLAN = "df6bcb19745795bf52f83746a731e0e7b7cb39ff8c6459a3ed1d5dcf691045b0"
PINS = {
    "burst": "86c51219dd56326cb3afad25ef20c15e318d1099056dbe8f247ae9e071d7a2df",
    "matched": "5218b1d81ff140cdbefbc0f741d144e28bde5ee1fb220033d38470265def78e4",
}


def calibration():
    require(
        digest(CAL)
        == "2c2c23b9bd6d8b2358d5d2847d0950c97391aa5296b907e0aa76cafc3a25ac7d",
        "calibration",
    )
    return json.loads(CAL.read_text())["rows"]


def uncertainty(z):
    q = z["root_value"]
    require(-1 <= q <= 1, "value")
    return 1 - q * q


def allocate(mode, cal, rows, query):
    n = len(rows)
    require(mode in POLICIES and n > 0 and n % 2 == 0, "policy")
    if mode == "uncertainty":
        prices = j.opportunity([uncertainty(r["short"]) for r in cal], n)
    else:
        ctrl = Likelihood(n, cal) if mode == "likelihood" else j.Allocator(mode, n, cal)
    tickets = []
    remaining = n // 2
    due = Counter()
    visible = 0
    for i, r in enumerate(rows):
        require(
            set(r) == {"legal", "moves", "short"}
            and set(r["short"])
            == {"sims_total", "chosen_idx", "root_value", "visit_probs"}
            and r["short"]["sims_total"] == 48,
            "short only",
        )
        visible += due[i]
        if mode == "uncertainty":
            s = uncertainty(r["short"])
            w = dict(
                i=i,
                b=remaining,
                buy=j.buy(n - i, remaining, s, prices),
                score=s,
                observed=0,
            )
        else:
            w = ctrl.decide(r)
        require(w["b"] == remaining and w["observed"] == visible, "feedback delay")
        if w["buy"]:
            a = query(i)
            remaining -= 1
            if mode in ("rank", "reopen", "likelihood"):
                due[2 * (i // 2 + 2)] += 1
        else:
            a = r["short"]["chosen_idx"]
        if mode != "uncertainty":
            ctrl.finish(w, r, a)
        tickets.append(w)
    require(remaining == 0, "budget")
    return tickets


def reference(gains, initial):
    d = law(Counter(gains), len(gains) // 2)
    h = {str(initial - x): str(c) for x, c in d.items()}
    return dict(
        expect=initial - sum(gains) / 2,
        best=initial - max(d),
        worst=initial - min(d),
        mass=h,
    )


def load(m, meta, panel):
    all_rows = []
    for k in LANES:
        streams = []
        for s, a in meta.items():
            p = ROOT / s / "records" / (m + "-" + k + ".jsonl")
            require(digest(p) == a["models"][m]["lanes"][k]["raw"], "records")
            streams.append(list(map(json.loads, p.read_text().splitlines())))
        cases = [r for r in panel if r["lane"] == k][192:]
        for i, (case, x, y) in enumerate(zip(cases, *streams, strict=True), 192):
            require(i == x["i"] == y["i"], "index")
            a, b = x["rows"][0], y["rows"][0]
            pre, end = a["actual"], b["actual"]
            require(
                not b["buy"]
                and a["keys"] == b["keys"]
                and a["work"] == b["work"]
                and pre["gpu_blocks"] == end["gpu_blocks"] == len(a["keys"]) == 1,
                "neural cost",
            )
            w = a["work"]
            require(
                w["uniform_rows"] == 0
                and w["real_rows"] == len(a["keys"][0])
                and w["requests"] == [w["real_rows"]],
                "rows",
            )
            eligible = pre["sims_total"] == 48
            require(
                (pre["sims_total"], end["sims_total"])
                == ((48, 160) if eligible else (16, 16))
                and (eligible or pre == end),
                "branch",
            )
            short = {
                q: pre[q]
                for q in ("sims_total", "chosen_idx", "visit_probs", "root_value")
            }
            obs = dict(moves=case["moves"], legal=case["legal"], short=short)
            vals = dict(zip(case["legal"], case["values"], strict=True))
            start, stop = [
                max(vals.values()) - vals[z["chosen_idx"]] for z in [pre, end]
            ]
            all_rows.append(
                dict(
                    lane=k,
                    i=i,
                    observation=obs,
                    eligible=eligible,
                    action=end["chosen_idx"],
                    s=start,
                    t=stop,
                    work=w,
                )
            )
    require(
        len(all_rows) == 320 and sum(r["eligible"] for r in all_rows) == 266, "support"
    )
    return sorted(all_rows, key=lambda r: (r["i"], LANES.index(r["lane"])))


def summarize(rows, tickets, ref):
    bi = iter(tickets)
    costs = Counter()
    lanes = {
        k: Counter(n=0, paid=0, short=0, long=0, actual=0, automatic=0) for k in LANES
    }
    for r in rows:
        c = lanes[r["lane"]]
        flag = r["eligible"] and next(bi)["buy"]
        z = r["t"] if flag else r["s"]
        c.update(
            n=int(r["eligible"]),
            paid=int(flag),
            short=r["s"],
            long=r["t"],
            actual=z,
            automatic=int(not r["eligible"]),
        )
        costs.update(
            requests=1,
            calls=1,
            real=r["work"]["real_rows"],
            slots=r["work"]["slots"],
            sims=r["observation"]["short"]["sims_total"] + 112 * flag,
        )
    require(
        costs["sims"] == 28528 and sum(v["paid"] for v in lanes.values()) == 133, "cost"
    )
    loss = sum(v["actual"] for v in lanes.values())
    lane_ref = sum(
        v["short"] - v["paid"] * (v["short"] - v["long"]) / v["n"]
        for v in lanes.values()
    )
    tail = sum(int(v) for k, v in ref["mass"].items() if int(k) <= loss) / sum(
        map(int, ref["mass"].values())
    )
    family = {
        f: mean(v["actual"] / 64 for k, v in lanes.items() if GAMES[k] == f)
        for f in sorted({GAMES[k] for k in LANES})
    }
    return dict(
        loss=loss,
        family=family,
        macro=mean(family.values()),
        random_within_lane=lane_ref,
        within=lane_ref - loss,
        between=ref["expect"] - lane_ref,
        tail=tail,
        work=costs,
        lanes=lanes,
        mask="".join(str(int(t["buy"])) for t in tickets),
    )


def run(dst):
    require(digest(dst / "protocol.txt") == PLAN, "protocol")
    panel_path = ROOT / "panel/new/panel.jsonl"
    panel = list(map(json.loads, panel_path.read_text().splitlines()))
    meta = {}
    for s, h in PINS.items():
        p = ROOT / s / "records/manifest.json"
        require(digest(p) == h, "manifest")
        meta[s] = json.loads(p.read_text())
        require(meta[s]["panel"] == digest(panel_path), "panel")
    require(meta["burst"]["baseline"] == meta["matched"]["baseline"], "baseline")
    cal = calibration()
    res = {}
    for m in MODELS:
        x, y = [a["models"][m] for a in meta.values()]
        require(
            x["checkpoint"] == y["checkpoint"]
            and all(
                x["lanes"][k]["observer"] == y["lanes"][k]["observer"] for k in LANES
            ),
            "weights",
        )
        pool = load(m, meta, panel)
        active = [r for r in pool if r["eligible"]]
        base = sum(r["s"] for r in pool)
        gains = [r["s"] - r["t"] for r in active]
        ref = reference(gains, base)
        result = dict(
            support=fingerprint([(r["lane"], r["i"]) for r in active]),
            short=base,
            long=base - sum(gains),
            automatic_loss=sum(r["s"] for r in pool if not r["eligible"]),
            gains=sorted(Counter(gains).items()),
            random=ref,
            checkpoint=x["checkpoint"],
            orders={},
        )
        for name, rows in (("forward", pool), ("reverse", pool[::-1])):
            q = [r for r in rows if r["eligible"]]
            methods = {}
            for policy in POLICIES:
                tickets = allocate(
                    policy, cal, [r["observation"] for r in q], lambda i: q[i]["action"]
                )
                methods[policy] = summarize(rows, tickets, ref)
                z = dst / f"{m}-{name}-{policy}.json"
                z.write_text(encode(tickets))
                methods[policy]["tickets"] = digest(z)
            result["orders"][name] = methods
        res[m] = result
    require(
        len({v["support"] for v in res.values()}) == 1
        and len(
            {
                fingerprint(r["work"])
                for a in res.values()
                for b in a["orders"].values()
                for r in b.values()
            }
        )
        == 1,
        "common work",
    )
    return dict(
        **DEV,
        post_hoc=True,
        protocol=PLAN,
        source=digest(Path(__file__)),
        allocator=digest(Path(j.__file__)),
        input=PINS,
        calibration=digest(CAL),
        lanes=LANES,
        panel=digest(panel_path),
        binary={k: a["binary"] for k, a in meta.items()},
        results=res,
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
