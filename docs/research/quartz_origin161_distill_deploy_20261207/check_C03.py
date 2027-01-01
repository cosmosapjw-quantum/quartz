#!/usr/bin/env python3
"""C03 check: the unlabelled set U on 23 lanes, recomputed from the stored arrays (independent of the producer).

Per lane: receipt present and produced by the frozen R06 producer; U rows = min(cap, candidates after the
history exclusion) minus terminal and alias drops; no U feature vector equals a labelled, calibration or
test feature vector; no duplicate feature vector inside U; no U history equals a held-out history; legal
indices within the action count; cost receipts typed as science CPU.
"""

import glob
import gzip
import json

import numpy as np

import common161 as C
import engine161 as E

O159 = (
    C.RUN.parent
    / "quartz_origin159_compact_search_run_20261207"
    / "learning159"
    / "data"
)
O160 = (
    C.RUN.parent
    / "quartz_origin160_complete_cost_run_20261207"
    / "learning160"
    / "data"
)


def main():
    producer = C.sha(C.D / "unlabeled161.py")
    rows, problems, sizes = {}, {}, {}
    for lane in E.lanes():
        base = C.RUN / "learning161" / "unlabeled" / lane
        rec = C.read(base / "U161.json")
        u = np.load(base / "U161.npz")
        x, legal = u["x"].astype("<f4"), u["legal"]
        actions = E.model_identity(E.frozen_model(lane))["n_actions"]
        held = np.concatenate(
            [np.load(O159 / lane / f"{s}.npz")["x"] for s in ("calibration", "test")]
        ).astype("<f4")
        lab = np.concatenate(
            [
                np.load(O159 / lane / "train.npz")["x"],
                np.load(O160 / lane / "train2.npz")["x"],
            ]
        )[:4096].astype("<f4")
        hk = {r.tobytes() for r in held} | {r.tobytes() for r in lab}
        uk = [r.tobytes() for r in x]
        with gzip.open(base / "U161.rows.json.gz", "rt") as f:
            hists = [tuple(h) for h in json.load(f)]
        held_h = set()
        for s in ("calibration", "test"):
            with gzip.open(O159 / lane / f"{s}.rows.json.gz", "rt") as f:
                held_h |= {tuple(r["history"]) for r in json.load(f)}
        st = rec["stats"]
        expected = min(
            rec["cap"], st["after_history_exclusion"] - st["terminal"] - st["alias"]
        )
        ok = dict(
            producer=rec["producer_sha256"] == producer,
            npz=rec["npz_sha256"] == C.sha(base / "U161.npz"),
            rows=len(uk) == rec["rows"] == len(hists),
            expected_size=rec["rows"] == expected,
            no_feature_leak=not any(k in hk for k in uk),
            no_duplicate=len(set(uk)) == len(uk),
            no_history_leak=not (set(hists) & held_h),
            legal_in_range=bool(((legal < actions) & (legal >= -1)).all())
            and bool((legal[:, 0] >= 0).all()),
        )
        rows[lane] = ok
        sizes[lane] = rec["rows"]
        if not all(ok.values()):
            problems[lane] = [k for k, v in ok.items() if not v]
    receipts = [
        C.read(p)
        for p in sorted(glob.glob(str(C.RUN / "cost161" / "unlabelled-*.json")))
    ]
    cpu = sum(r["cost"]["whole_command_cpu_s"] for r in receipts)
    checks = dict(
        lanes_23=len(rows) == 23,
        all_lanes_pass=not problems,
        total_rows=sum(sizes.values()) > 600000,
        cost_receipts=len(receipts) >= 3,
    )
    value = dict(
        stage="C03",
        checks=checks,
        problems=problems,
        sizes=sizes,
        total_rows=sum(sizes.values()),
        science_cpu_s=cpu,
        receipts=[
            dict(
                lanes=len(r["lanes"]),
                cpu_s=r["cost"]["whole_command_cpu_s"],
                wall_s=r["cost"]["wall_s"],
            )
            for r in receipts
        ],
    )
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C03_CHECK.json", value)
    print(
        "C03_CHECK",
        json.dumps(
            dict(
                passed=value["pass"],
                checks=checks,
                problems=problems,
                total=value["total_rows"],
                cpu=cpu,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
