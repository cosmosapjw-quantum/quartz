#!/usr/bin/env python3
"""R06 numerical check: size of the unlabeled distillation set U per lane.

U = distinct proper prefixes of the histories of the labeled training rows (Origin159 train rows and
Origin160 train2 rows), minus every history that is a labeled training row, a calibration row or a test
row (exact move-sequence identity; transpositions reached by another move order are not detected).
Positions on the training trajectories are on the training distribution and need no search label.
"""

import gzip
import json

import numpy as np

import engine161 as E


def rows(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def key(history):
    h = (
        history[1]
        if isinstance(history, (list, tuple))
        and len(history) == 2
        and isinstance(history[1], list)
        else history
    )
    return tuple(h)


def lane_u(lane):
    train = rows(E.OUT159 / "data" / lane / "train.rows.json.gz") + rows(
        E.OUT160 / "data" / lane / "train2.rows.json.gz"
    )
    held = {
        key(r["history"])
        for name in ("calibration", "test")
        for r in rows(E.OUT159 / "data" / lane / f"{name}.rows.json.gz")
    }
    labeled = {key(r["history"]) for r in train}
    u = set()
    for r in train:
        h = key(r["history"])
        for k in range(len(h)):
            u.add(h[:k])
    u -= labeled
    removed = len(u & held)
    u -= held
    lengths = [len(x) for x in u]
    return dict(
        train_rows=len(train),
        labeled_distinct=len(labeled),
        u=len(u),
        removed_heldout=removed,
        u_over_labeled=len(u) / max(1, len(labeled)),
        median_ply=float(np.median(lengths)) if lengths else None,
    )


def main():
    out = {lane: lane_u(lane) for lane in E.lanes()}
    total = sum(v["u"] for v in out.values())
    value = dict(
        schema="origin161_unlabeled_set/v1",
        lanes=out,
        total_u=total,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "UNLABELED161.json", value)
    print(
        "UNLABELED161",
        total,
        json.dumps(
            {
                l: (v["u"], round(v["u_over_labeled"], 2), v["removed_heldout"])
                for l, v in out.items()
            }
        ),
    )


if __name__ == "__main__":
    main()
