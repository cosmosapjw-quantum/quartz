"""An actual CUDA extension control coupled to the original reopen stream."""

from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

from . import paid_leaf as p, paid_live as v, paid_pairs as a
from .dev_replay import require, digest, DEV

LIVE = (
    Path(__file__).resolve().parents[2] / "docs/research/quartz-paid-20270101/LIVE.json"
)
ANCHOR = "7d464a6606d433a238264e8f3df782f9b5da4176810040a863aa6abaf412ea76"


class Supplement:
    def __init__(self, shadow, seed):
        self.shadow = shadow
        self.rng = np.random.default_rng(seed)
        self.remaining = 48
        self.extra = 24

    def decide(self, row):
        base = self.shadow.decide(row)
        take = False
        if not base["buy"]:
            require(
                0 <= self.extra <= self.remaining and self.remaining > 0, "exhausted"
            )
            take = bool(self.rng.integers(self.remaining) < self.extra)
            self.remaining -= 1
            self.extra -= int(take)
        return dict(shadow=base, buy=base["buy"] or take, extra=take)

    def publish(self, ticket, chosen):
        visible = chosen if ticket["shadow"]["buy"] else None
        self.shadow.publish(visible)
        return visible


def draws(seed):
    gen = np.random.default_rng(seed)
    left = 24
    for remaining in range(48, 0, -1):
        accept = int(gen.integers(remaining)) < left
        left -= int(accept)
        yield accept
    require(left == 0, "quota")


def stream(sess, pool, listener, lane, size, model, log, smoke):
    seed = 5301000 + p.LANES.index(lane)
    shadow = v.Controller("reopen", v.m.load(lane), v.j.training())
    ctrl = Supplement(shadow, seed)
    for r in p.inputs(size, lane):
        z = p.play(sess, pool, listener, lane, r, ctrl.decide)
        if z["offer"] is not None:
            z["feedback"] = ctrl.publish(
                z["ticket"],
                z["actual"]["chosen_idx"] if z["ticket"]["shadow"]["buy"] else None,
            )
        p.t.log(log, dict(i=r["i"], **z))
        if shadow.i == 96:
            break
    require(
        shadow.i == 96 and shadow.b == ctrl.extra == ctrl.remaining == 0, "incomplete"
    )
    return dict(
        seed=seed,
        arrivals=r["i"] + 1,
        offers=shadow.i,
        source=digest(Path(__file__)),
        checkpoint=digest(v.m.OUT / (v.m.g.family(lane) + ".pt")),
    )


def rows(folder, model, k, sha):
    path = folder / f"{model}-{k}.jsonl"
    require(digest(path) == sha, "raw records")
    return list(map(json.loads, path.read_text().splitlines()))


def audit(path):
    require(digest(LIVE) == ANCHOR, "LIVE")
    old = json.loads(LIVE.read_text())
    meta = json.loads((path / "manifest.json").read_text())
    require(
        all(
            meta[k] == old["manifest"][k]
            for k in ("source", "binary", "panel", "baseline", "size")
        ),
        "run identity",
    )
    result = dict(**DEV, post_hoc=True, live=ANCHOR, manifest=meta, results={})
    for m in p.MODELS:
        report = result["results"][m] = dict(lanes={})
        prior = old["results"][m]
        base = old["manifest"]["models"][m]
        require(base["checkpoint"] == meta["models"][m]["checkpoint"], "evaluator")
        totals = Counter()
        for k in p.LANES:
            before = base["lanes"][k]
            current = meta["models"][m]["lanes"][k]
            require(
                all(
                    before[t] == current[t]
                    for t in ("arrivals", "observer", "checkpoint", "offers")
                ),
                "observer",
            )
            require(
                current["seed"] == 5301000 + p.LANES.index(k)
                and current["source"] == digest(Path(__file__)),
                "sampler",
            )
            planned = iter(draws(current["seed"]))
            raw = rows(path, m, k, current["raw"])
            shadow = rows(p.ROOT / "live/records", m, k, before["raw"])
            control = prior["lanes"][k]
            charges = Counter(regret=0, shadow_regret=0)
            paid = []
            for i, (r, x, w) in enumerate(
                zip(a.get(8, m, k), raw, shadow, strict=True)
            ):
                y = w["rows"]["reopen"]
                require(
                    i == w["i"] == r["i"] == x["i"] and x["offer"] == y["offer"],
                    "position",
                )
                if x["offer"] is not None:
                    t = x["ticket"]
                    b = y["buy"]
                    require(
                        t["shadow"] == y["ticket"]
                        and b == bool(control["masks"]["reopen"][len(paid)]),
                        "shadow",
                    )
                    extra = False if b else next(planned)
                    require(
                        t["extra"] == extra and x["buy"] == t["buy"] == (b or extra),
                        "supplement",
                    )
                    require(
                        x["feedback"] == (y["actual"]["chosen_idx"] if b else None),
                        "feedback leak",
                    )
                    paid.append(int(x["buy"]))
                    charges.update(
                        extra=int(extra),
                        shadow=int(b),
                        tickets=1,
                        controller_ns=x["controller_ns"],
                    )
                else:
                    require(
                        not x["buy"] and "ticket" not in x and "feedback" not in x,
                        "auto",
                    )
                ref = r["gpu" if x["buy"] else "cpu"]
                require(
                    all(x[h] == ref[h] for h in ("offer", "work", "actual", "keys")),
                    "paired outcome",
                )
                a0 = x["actual"]
                bill = x["work"]
                require(
                    len(x["timing"]) == a0["gpu_blocks"] == 1 + int(x["buy"]),
                    "actual calls",
                )
                charges.update(
                    arrivals=1,
                    regret=ref["loss"],
                    shadow_regret=r["gpu" if y["buy"] else "cpu"]["loss"],
                    sims=a0["sims_total"],
                    buy=int(x["buy"]),
                    calls=a0["gpu_blocks"],
                    rows=bill["real_rows"],
                    slots=bill["slots"],
                    rtt_ns=x["rtt"],
                    worker_elapsed_ns=sum(t[0] for t in x["timing"]),
                    worker_reported_ns=sum(t[2] for t in x["timing"]),
                )
            require(
                next(planned, None) is None
                and charges["shadow"] == 48
                and charges["extra"] == 24
                and sum(paid) == 72
                and charges["shadow_regret"] == control["loss"]["reopen"],
                "audit",
            )
            report["lanes"][k] = dict(charges, mask=paid)
            totals.update(charges)
        report.update(
            totals=dict(totals), expected_regret=prior["totals"]["at72"]["reopen"]
        )
        print(m, report["totals"], "conditional", report["expected_regret"])
    return result


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    p.run(dest, 8, p.MODELS, stream)
    (dest / "EXTRA.json").write_text(
        json.dumps(audit(dest), indent=2, allow_nan=False) + "\n"
    )
