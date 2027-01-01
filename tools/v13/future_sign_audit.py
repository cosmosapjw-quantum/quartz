"""Independent label reconstruction and policy penalties from raw action IDs."""

from pathlib import Path
from fractions import Fraction
import json
import sys

import numpy as np
from . import future_sign as f, future_sign_eval as z, online_verify as v
from .dev_replay import DEV, digest, require


def exposure(pairs):
    probability = Fraction(1)
    expectation = Fraction(0)
    variance = 0
    for h, k in pairs:
        q = Fraction(int(h == 0) + int(k == 0), 2)
        probability *= q
        expectation += 1 - q
        variance += (h + k) ** 2
    return dict(
        zero_probability=str(probability),
        expected_nonzero=float(expectation),
        variance_sum=variance,
    )


def outcomes(panel, folder, model, lane):
    meta = json.loads((folder / "endpoints.json").read_text())
    path = folder / "records" / (model + "-" + lane + ".jsonl")
    require(digest(path) == meta["models"][model]["lanes"][lane]["raw"], "raw")
    table = [
        t for t in map(json.loads, panel.read_text().splitlines()) if t["lane"] == lane
    ]
    rows = []
    for i, (case, raw) in enumerate(
        zip(table, map(json.loads, path.read_text().splitlines()), strict=True)
    ):
        pre = raw["short"]["actual"]
        end = raw["long"]["actual"]
        require(
            i == raw["i"]
            and (pre["sims_total"], end["sims_total"]) in ((16, 16), (48, 160)),
            "index",
        )
        if pre["sims_total"] == 16:
            continue
        a, b = (
            case["values"][case["legal"].index(r["chosen_idx"])] for r in (pre, end)
        )
        opt = max(case["values"])
        rows.append((i, opt - a, opt - b, b - a))
    return rows


def audit(root):
    claim = root / "eval/report.json"
    check = json.loads(claim.read_text())
    fit = z.fit_record(root)
    require(
        digest(f.b.r.PANEL) == fit["panel"]
        and digest(v.PANEL) == v.PIN
        and fit == check["metadata"],
        "inputs",
    )
    rng = np.random.Generator(np.random.PCG64(540005))
    data = {}
    training = {}
    with np.load(root / "weights/features.npz") as archive:
        for k in f.c.LANES:
            rows = outcomes(f.b.r.PANEL, f.c.ROOT / "replica", "Gen2-174", k)
            hg = [r[3] for r in rows]
            selected = []
            both = []
            pairs = list(zip(hg[::2][: len(rows) // 2], hg[1::2], strict=True))
            data[k] = pairs
            flags = rng.integers(2, size=len(pairs))
            for (h, g), b in zip(pairs, flags, strict=True):
                selected.append(2 * h if b else -2 * g)
                both.append(h - g)
            require(
                np.array_equal(selected, archive[k + "_selected"])
                and np.array_equal(both, archive[k + "_both"])
                and np.array_equal(flags, archive[k + "_coin"]),
                "training labels",
            )
            training[k] = dict(
                n=len(pairs),
                selected=sum(x != 0 for x in selected),
                both=sum(x != 0 for x in both),
                **exposure(pairs),
            )
    support = {}
    for fam, r in fit["folds"].items():
        require(
            set(r["train"])
            == {
                k
                for k in data
                if not (k.startswith("othello") if fam == "othello" else fam == k)
            },
            "training",
        )
        pool = [pair for k in r["train"] for pair in data[k]]
        require(len(pool) == r["pairs"], "count")
        support[fam] = exposure(pool)
    comparisons = 0
    decisions = 0
    for m, orders in check["results"].items():
        lanes = {k: outcomes(v.PANEL, v.ROOT / "endpoints", m, k) for k in f.c.LANES}
        for order, d in orders.items():
            path = root / "eval" / (m + "_" + order + ".json")
            require(digest(path) == d["raw"], "raw results")
            rows = json.loads(path.read_text())
            for arm, report in d["arms"].items():
                loss = 0
                errors = 0
                target = []
                pred = []
                for k, raw in rows.items():
                    low = 0
                    r = lanes[k][:: (-1 if order == "reverse" else 1)]
                    n = len(r) // 2
                    require(
                        [x[0] for x in r[: 2 * n]] == raw["index"]
                        and d["odd"][k] == len(r) % 2,
                        "prefix",
                    )
                    steps = raw["arms"][arm]
                    require(len(steps["first"]) == n, "rights")
                    for j, first in enumerate(steps["first"]):
                        x, y = r[2 * j : 2 * j + 2]
                        low += x[2] + y[1] if first else x[1] + y[2]
                        g = x[3] - y[3]
                        errors += g * (1 if first else -1) < 0
                        decisions += 1
                        if steps["pred"] is not None:
                            p = steps["pred"][j]
                            require((p >= 0) == first, "policy sign")
                            target.append(g)
                            pred.append(p)
                    require(low == report["lane"][k], "position regret")
                    loss += low
                require(
                    loss == report["loss"] and errors == report["errors"], "aggregate"
                )
                if pred:
                    mse = sum(
                        (a - b) ** 2 for a, b in zip(target, pred, strict=True)
                    ) / len(pred)
                    require(
                        abs(mse - report["numeric"]["candidate_mse"]) < 1e-12, "risk"
                    )
                comparisons += 1
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        report=digest(claim),
        training=training,
        support=support,
        comparisons=comparisons,
        decisions=decisions,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
