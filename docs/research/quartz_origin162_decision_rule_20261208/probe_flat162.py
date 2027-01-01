#!/usr/bin/env python3
"""R06 probe: what the frozen networks see, by side to move (parity of the history length), on the Origin159
training rows of every lane (2,048 per lane; features x as written by the native encoder, teacher targets).

Per lane and parity: rows; the share of the mean feature vector in the feature energy, ||mean x||^2 / mean ||x||^2
(1 = every position looks the same to the network); the median cosine between distinct positions; the median feature
norm; the median largest teacher target (policy) and largest raw prior of the data's network (raw_policy).
Output RUN/probe162/FLAT162.json."""

import gzip
import json

import numpy as np

import engine162 as E

OUT = E.RUN / "probe162"


def lane_stats(lane):
    d = np.load(E.OUT159 / "data" / lane / "train.npz")
    with gzip.open(E.OUT159 / "data" / lane / "train.rows.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == d["x"].shape[0]
    parity = np.array([len(r["history"]) % 2 for r in rows])
    x = d["x"].astype(np.float64)
    out = {}
    rng = np.random.default_rng(162)
    for p in (0, 1):
        m = parity == p
        xs = x[m]
        if len(xs) < 2:
            continue
        energy = float(np.mean(np.sum(xs**2, axis=1)))
        mean = xs.mean(axis=0)
        unit = xs / np.maximum(np.linalg.norm(xs, axis=1, keepdims=True), 1e-12)
        idx = rng.choice(len(xs), size=min(256, len(xs)), replace=False)
        cos = unit[idx] @ unit[idx].T
        off = cos[~np.eye(len(idx), dtype=bool)]
        pol = d["policy"][m]
        raw = d["raw_policy"][m]
        vis = d["visits"][m]
        out[f"parity{p}"] = dict(
            rows=int(m.sum()),
            mean_share=float(np.sum(mean**2) / energy),
            median_visited_moves=float(np.median((vis > 0).sum(axis=1))),
            single_visit_share=float((vis == 1).sum() / max((vis > 0).sum(), 1)),
            median_visits=float(np.median(vis.sum(axis=1))),
            median_cosine=float(np.median(off)),
            median_norm=float(np.median(np.linalg.norm(xs, axis=1))),
            median_target_max=float(np.median(pol.max(axis=1))),
            median_raw_max=float(np.median(raw.max(axis=1))),
            actions=int(d["policy"].shape[1]),
        )
    return out


def main():
    lanes = {lane: lane_stats(lane) for lane in E.lanes()}
    for lane, v in lanes.items():
        print(
            "FLAT162",
            lane,
            " ".join(
                f"p{p[-1]}:share={s['mean_share']:.3f},vis={s['median_visited_moves']:.0f},one={s['single_visit_share']:.2f},"
                f"tmax={s['median_target_max']:.3f},rawmax={s['median_raw_max']:.3f}"
                for p, s in v.items()
            ),
            flush=True,
        )
    E.write(
        OUT / "FLAT162.json",
        dict(
            schema="origin162_flat_probe/v1",
            lanes=lanes,
            producer_sha256=E.sha(__file__),
        ),
    )


if __name__ == "__main__":
    main()
