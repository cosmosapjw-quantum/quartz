"""Replay all live actions against separate intervention pairs, count marginal billing."""

import json
from pathlib import Path
from collections import Counter
from . import paid_pairs as a, paid_live as t
from .dev_replay import DEV, require, digest
from .paid_leaf import ROOT, MODELS, LANES, N


def verify_match(z, r):
    expected = r["gpu" if z["buy"] else "cpu"]
    require(
        z["offer"] == expected["offer"]
        and all(z[key] == expected[key] for key in ("actual", "work", "keys")),
        "endpoint mismatch",
    )
    return expected["loss"]


def supplement(uncounted, k):
    require(0 <= k <= len(uncounted) and len(uncounted) > 0, "quota")
    return sum(uncounted) * k / len(uncounted)


def score(src, out):
    meta = json.loads((src / "manifest.json").read_text())
    require(meta["source"] == digest(Path(a.p.__file__)), "runner")
    report = dict(**DEV, source=digest(Path(__file__)), manifest=meta, results={})
    for model in MODELS:
        x = meta["models"][model]
        bank = {b: [] for b in [*t.MODES, "truth"]}
        per = {}
        aggregate = {k: Counter() for k in t.MODES}
        prices = {k: [] for k in t.MODES}
        rtt = {k: [] for k in t.MODES}
        for lane in LANES:
            f = src / f"{model}-{lane}.jsonl"
            info = x["lanes"][lane]
            require(
                info["raw"] == digest(f)
                and info["source"] == digest(Path(t.__file__))
                and info["checkpoint"]
                == digest(t.m.OUT / (t.m.g.family(lane) + ".pt")),
                "lineage",
            )
            masks = {k: [] for k in t.MODES}
            loss = {k: 0 for k in t.MODES}
            gains = []
            c = 0
            with f.open() as log:
                for z, r in zip(
                    map(json.loads, log), a.get(8, model, lane), strict=True
                ):
                    require(
                        z["i"] == r["i"] and set(z["rows"]) == set(t.MODES), "index"
                    )
                    c += r["cpu"]["loss"]
                    if r["gpu"]["buy"]:
                        gains.append(r["gain"])
                        bank["truth"].append(r["gain"])
                    for k, w in z["rows"].items():
                        loss[k] += verify_match(w, r)
                        if w["offer"] is not None:
                            q = w["ticket"]
                            require(
                                q["i"] == len(masks[k])
                                and q["buy"] == w["buy"]
                                and q["b"] == 48 - sum(masks[k]),
                                "noncausal index",
                            )
                            masks[k].append(int(q["buy"]))
                            prices[k].append(w["controller_ns"])
                            bank[k].append(q["raw"])
                        bill = w["work"]
                        rtt[k].append(w["rtt"])
                        aggregate[k].update(
                            dict(
                                requests=1,
                                buys=int(w["buy"]),
                                calls=len(bill["requests"]),
                                slots=bill["slots"],
                                rows=bill["real_rows"],
                                sims=w["actual"]["sims_total"],
                            )
                        )
            require(
                len(gains) == N
                and all(len(v) == N and sum(v) == N // 2 for v in masks.values()),
                "budget",
            )
            enriched = {}
            for k, mask in masks.items():
                require(
                    loss[k] == c - sum(y * b for y, b in zip(gains, mask, strict=True)),
                    "independent counterfactual",
                )
                enriched[k] = loss[k] - supplement(
                    [y for y, b in zip(gains, mask, strict=True) if not b], 24
                )
            per[lane] = dict(
                cpu=c,
                gpu=c - sum(gains),
                uniform=c - sum(gains) / 2,
                oracle=c - sum(sorted(gains, reverse=True)[:48]),
                loss=loss,
                at72=enriched,
                masks=masks,
                gains=gains,
            )
        require(
            all(z == aggregate["alternate"] for z in aggregate.values()), "unbalanced"
        )
        totals = {
            k: sum(x[k] for x in per.values())
            for k in ("cpu", "gpu", "uniform", "oracle")
        }
        for label in ("loss", "at72"):
            totals[label] = {k: sum(x[label][k] for x in per.values()) for k in t.MODES}
        totals["hamming"] = {
            k: sum(
                i != j
                for x in per.values()
                for i, j in zip(x["masks"][k], x["masks"]["rank"], strict=True)
            )
            for k in t.MODES
        }
        data = out / (model + ".json")
        data.write_text(json.dumps(bank, allow_nan=False) + "\n")
        report["results"][model] = dict(
            totals=totals,
            lanes=per,
            work=aggregate,
            controller_ns={k: a.quant(v) for k, v in prices.items()},
            rtt={k: a.quant(v) for k, v in rtt.items()},
            vectors=digest(data),
        )
        print(model, totals, dict(aggregate["alternate"]))
    return report


if __name__ == "__main__":
    out = ROOT / "live"
    (out / "live.json").write_text(
        json.dumps(score(out / "records", out), indent=2, allow_nan=False) + "\n"
    )
