"""Paired leaf audit, including all early exits, reference reruns and exact actions."""

from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np
from . import paid_leaf as p, jan_gain as g
from .dev_replay import require, digest, DEV

PINS = {
    6: "c1b8ca3a62c275335a25fd12a3edf391adcd0e052b138fdc3ef9e8675842e44d",
    8: "0b641df32ec77bb28affef3edf5f3b6c8506388ffe4918760dada797e1b8fd19",
}


def root(size):
    return p.ROOT / ("six" if size == 6 else "eight") / "records"


def quant(values):
    return dict(
        n=len(values),
        median=float(np.median(values)),
        p95=int(np.quantile(values, 0.95, method="higher")),
        total=sum(map(int, values)),
    )


def get(size, model, lane):
    folder = root(size)
    path = folder / "manifest.json"
    require(digest(path) == PINS[size], "manifest")
    a = json.loads(path.read_text())
    meta = a["models"][model]["lanes"][lane]
    f = folder / f"{model}-{lane}.jsonl"
    require(
        meta["raw"] == digest(f)
        and digest(p.PANEL[size]) == a["panel"]
        and a["source"] == digest(Path(p.__file__)),
        "data",
    )
    rows = list(map(json.loads, f.read_text().splitlines()))
    refs = [
        z
        for z in map(json.loads, p.PANEL[size].read_text().splitlines())
        if z["lane"] == lane
    ]
    require(len(rows) == meta["arrivals"], "arrivals")
    for r, x, y in zip(rows, p.inputs(size, lane), refs):
        require(all(r[k] == v for k, v in x.items()), "order")
        off, on = r["cpu"], r["gpu"]
        p.pair(off, on)
        if r["ref"] is not None:
            require(
                p.t.same(off["actual"], r["ref"]["actual"])
                and off["work"] == r["ref"]["work"]
                and off["keys"] == r["ref"]["keys"],
                "anchor",
            )
        val = dict(zip(y["legal"], y["values"], strict=True))
        for w in (off, on):
            require(
                len(w["timing"]) == len(w["keys"]) == w["actual"]["gpu_blocks"]
                and w["work"]["uniform_rows"] == 0,
                "calls",
            )
            w["loss"] = max(val.values()) - val[w["actual"]["chosen_idx"]]
        r["gain"] = off["loss"] - on["loss"]
        yield r


def describe(rows):
    paid = [r for r in rows if r["gpu"]["buy"]]
    c = sum(r["cpu"]["loss"] for r in rows)
    q = sum(r["gpu"]["loss"] for r in rows)
    changes = sum(
        r["gpu"]["actual"]["chosen_idx"] != r["cpu"]["actual"]["chosen_idx"]
        for r in paid
    )
    extra = [r["gpu"]["timing"][-1] for r in paid]
    require(c - q == sum(r["gain"] for r in paid), "label leakage")
    return dict(
        arrivals=len(rows),
        opportunities=len(paid),
        matched_reference=sum(r["ref"] is not None for r in rows),
        changed=changes,
        loss_cpu=c,
        loss_gpu=q,
        benefit=c - q,
        gains=sorted(Counter(r["gain"] for r in paid).items()),
        simulations=sum(r["cpu"]["actual"]["sims_total"] for r in rows),
        worker_elapsed=quant([w[0] for w in extra]),
        worker_reported=quant([w[2] for w in extra]),
        paired_rtt_delta=quant([r["gpu"]["rtt"] - r["cpu"]["rtt"] for r in paid]),
    )


def fitdata(k):
    rows = [r for r in get(6, p.MODELS[0], k) if r["gpu"]["buy"]]
    x = np.stack([g.features(r, r["cpu"]["offer"]) for r in rows])
    y = np.array([r["gain"] for r in rows], float)
    cpu, gpu, short = [
        np.array([r[w][t]["chosen_idx"] for r in rows])
        for w, t in (("cpu", "actual"), ("gpu", "actual"), ("cpu", "offer"))
    ]
    return dict(x=x, y=y, flip=cpu != gpu, feedback=short != gpu)


def summarize(size):
    path = root(size) / "manifest.json"
    meta = json.loads(path.read_text())
    report = dict(
        **DEV,
        manifest=PINS[size],
        source=digest(Path(__file__)),
        protocol=meta,
        results={},
    )
    for m in meta["models"]:
        all_rows = []
        lanes = {}
        for k in p.LANES:
            rows = list(get(size, m, k))
            lanes[k] = describe(rows)
            all_rows.extend(rows)
            print(m, k, lanes[k]["gains"])
        report["results"][m] = dict(lanes=lanes, total=describe(all_rows))
        print(m, report["results"][m]["total"])
    return report


if __name__ == "__main__":
    size = int(sys.argv[1])
    (root(size).parent / "summary.json").write_text(
        json.dumps(summarize(size), indent=2) + "\n"
    )
