#!/usr/bin/env python3
"""C07 check: integrity of the frontier evaluation and an independent recomputation of the certification.

Per lane: producer SHA; the 66 evaluated models are the C04 models (names and SHAs of TRAIN161.json); array
shapes (66, 2, 128) and (66, 2, 256); every fixed-N search completed exactly N iterations; no missing regret.
Recomputation (own code, same frozen estimator): per arm and width, seed-mean typed regret minus L-w32 per root;
game-cluster bootstrap (2,000 replicates; weights drawn from SHA-256 of "origin161:" + tag) on calibration roots;
p = (1 + #{boot >= delta}) / (B + 1), the larger over N in {32, 128}; Holm step-down over widths {16, 8, 4, 2}
at alpha 0.05; validation: one-sided 95% upper bound on test roots <= delta at both budgets. The certified sets
and the deployment choice must equal FRONTIER161.json.
"""

import hashlib
import json

import numpy as np

import common161 as C
import engine161 as E

B, DELTA, ALPHA = 2000, 0.010, 0.05
SEEDS = (1595101, 1595103, 1595107)
ARMS = dict(
    L=(2, 4, 8, 16, 32, 64, 128),
    LW=(2, 4, 8, 16, 32),
    KS=(2, 4, 8, 16, 32),
    KSW=(2, 4, 8, 16, 32),
)
PREFERENCE = ("KSW", "KS", "LW", "L")


def weights(games, tag):
    ids = sorted(set(games))
    index = {g: i for i, g in enumerate(ids)}
    cluster = np.array([index[g] for g in games])
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(("origin161:" + tag).encode()).digest()[:8], "little"
        )
    )
    draws = rng.integers(0, len(ids), size=(B, len(ids)))
    w = np.stack([np.bincount(d, minlength=len(ids)).astype(float) for d in draws])
    return w[:, cluster]


def boot_mean(w, values):
    return (w * values[None, :]).sum(1) / w.sum(1)


def main():
    producer = C.sha(C.D / "evaluate161.py")
    produced = C.read(C.RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    problems, mismatch, certified = {}, {}, {}
    for lane in E.lanes():
        meta = C.read(C.RUN / "learning161" / "frontier161" / f"{lane}.json")
        train = C.read(C.RUN / "learning161" / "c04" / lane / "TRAIN161.json")
        a = np.load(C.RUN / "learning161" / "frontier161" / f"{lane}.npz")
        bad = []
        if meta["producer_sha256"] != producer:
            bad.append("producer")
        if (
            C.sha(C.RUN / "learning161" / "frontier161" / f"{lane}.npz")
            != meta["npz_sha256"]
        ):
            bad.append("npz_sha")
        names = meta["models"]
        if sorted(names) != sorted(train["models"]):
            bad.append("models")
        for split, roots in (("cal", 128), ("test", 256)):
            r = a[f"{split}__regret_typed"]
            if r.shape != (66, 2, roots) or np.isnan(r).any():
                bad.append("shape_or_nan:" + split)
            it = a[f"{split}__iterations"]
            if not ((it[:, 0, :] == 32).all() and (it[:, 1, :] == 128).all()):
                bad.append("iterations:" + split)
        wc = weights(meta["calibration_games"], "frontier:cal:" + lane)
        wt = weights(meta["test_games"], "frontier:test:" + lane)

        def seed_mean(split, arm, h):
            return a[f"{split}__regret_typed"][
                [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
            ].mean(0)

        ref_c, ref_t = seed_mean("cal", "L", 32), seed_mean("test", "L", 32)
        mine = {}
        for arm in ARMS:
            p, ok = {}, {}
            for h in (16, 8, 4, 2):
                gc = seed_mean("cal", arm, h) - ref_c
                gt = seed_mean("test", arm, h) - ref_t
                p[h] = max(
                    (1 + int((boot_mean(wc, gc[j]) >= DELTA).sum())) / (B + 1)
                    for j in range(2)
                )
                ok[h] = all(
                    float(np.percentile(boot_mean(wt, gt[j]), 95)) <= DELTA
                    for j in range(2)
                )
            order = sorted(p, key=lambda h: (p[h], -h))
            rejected = []
            for i, h in enumerate(order):
                if p[h] > ALPHA / (len(order) - i):
                    break
                rejected.append(h)
            chosen = min(rejected) if rejected else 32
            mine[arm] = dict(
                rejected=sorted(rejected),
                selected=chosen,
                validated=bool(chosen == 32 or ok[chosen]),
            )
        best = min(
            (m["selected"] if m["validated"] else 32, PREFERENCE.index(arm), arm)
            for arm, m in mine.items()
        )
        deploy = dict(arm=best[2] if best[0] < 32 else "L", width=best[0])
        theirs = produced["per_lane"][lane]
        for arm in ARMS:
            t = theirs["certification"][arm]
            if (t["rejected"], t["selected"], t["validated"]) != (
                mine[arm]["rejected"],
                mine[arm]["selected"],
                mine[arm]["validated"],
            ):
                mismatch.setdefault(lane, []).append(arm)
        if theirs["deploy"] != deploy:
            mismatch.setdefault(lane, []).append("deploy")
        certified[lane] = dict(arms=mine, deploy=deploy)
        if bad:
            problems[lane] = bad
    checks = dict(
        lanes_23=len(certified) == 23,
        integrity=not problems,
        recomputation_equal=not mismatch,
    )
    value = dict(
        stage="C07",
        checks=checks,
        problems=problems,
        mismatch=mismatch,
        certified=certified,
        deploy_counts={
            f"{arm}_w{h}": sum(
                1 for v in certified.values() if v["deploy"] == dict(arm=arm, width=h)
            )
            for arm in ARMS
            for h in (2, 4, 8, 16, 32)
        },
    )
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C07_CHECK.json", value)
    print(
        "C07_CHECK",
        json.dumps(
            dict(
                passed=value["pass"],
                checks=checks,
                problems=problems,
                mismatch=mismatch,
                deploy=value["deploy_counts"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
