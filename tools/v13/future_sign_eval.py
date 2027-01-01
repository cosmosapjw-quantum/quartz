"""Post-fit held-family transfer. First-prefix controller tied to its own history."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from . import future_sign as f, online_score as score
from .dev_replay import DEV, digest, require

KIT = "ec313f06cda808d46309f6c82ef26b20bf83874b939c9ded7776836cec1312af"
STREAM = "714ee00b139a7d8e8ff6a526083f7564418b7e2e5d5bd1c0ba6944ba73ed70fc"
ENDPOINTS = "c147ea197626b7f80e08daeb3534f50748d3804b6fdf03a780466ad9dd76e7ed"


def fit_record(root):
    base = root / "weights"
    meta = json.loads((base / "train.json").read_text())
    require(
        meta["source"] == digest(Path(f.__file__))
        and meta["protocol"] == f.PROTOCOL == digest(root / "protocol.txt")
        and digest(base / "features.npz") == meta["features"]
        and meta["data"] == f.model.ANCHOR,
        "training",
    )
    return meta


def reference(rows, mode):
    ctrl = score.policy.Pair(mode)
    flag = []
    for row in rows:
        t = ctrl.request(row["obs"])
        flag.append(t["buy"])
        ctrl.finish(row["action"] if flag[-1] else row["obs"]["short"]["chosen_idx"])
    require(all(a != b for a, b in zip(flag[::2], flag[1::2], strict=True)), "rights")
    return flag[::2]


def evaluate_lane(base, fold, rows, k):
    fam = f.g.family(k)
    require(k not in fold["train"] and fold["train"] == f.train_lanes(fam), "holdout")
    p = {}
    for mode in f.MODES:
        _, flag, margin = f.play(rows, mode, None)
        require(np.array_equal(flag, reference(rows, mode)), "baseline")
        p[mode] = dict(
            first=flag.tolist(),
            pred=(margin * fold["beta"]).tolist() if mode == "u" else None,
        )
        for label in f.LABELS:
            arm = label + "_" + mode
            path = base / (fam + "_" + arm + ".npz")
            require(digest(path) == fold["fits"][arm]["checkpoint"], "weights")
            with np.load(path) as data:
                a, h = data["a"], data["h"]

            def decide(i, x):
                return f.predict(x, a, h)[0] >= 0

            x, chosen, _ = f.play(rows, mode, decide)
            pred = f.predict(x, a, h)
            require(np.array_equal(pred >= 0, chosen), "scalar batch signs")
            p[arm] = dict(first=chosen.tolist(), pred=pred.tolist())
    # Open both labels after the last decision for this lane.
    return dict(
        index=[r["i"] for r in rows],
        short=[r["s"] for r in rows],
        long=[r["t"] for r in rows],
        arms=p,
    )


def totals(lanes, compare):
    ordered = list(lanes.values())
    short = np.concatenate([z["short"] for z in ordered])
    long = np.concatenate([z["long"] for z in ordered])
    d = (short - long)[::2] - (short - long)[1::2]
    first = long[::2] + short[1::2]
    second = short[::2] + long[1::2]
    require(np.array_equal(d, second - first), "value identity")
    best = int(np.minimum(first, second).sum())
    fair = float((first + second).sum() / 2)
    ans = {}
    baseline = np.concatenate([z["arms"]["u"]["pred"] for z in ordered]).tolist()
    for mode in ordered[0]["arms"]:
        flags = np.concatenate([z["arms"][mode]["first"] for z in ordered])
        reg = int(np.where(flags, first, second).sum())
        wrong = (flags != (d > 0)) & (d != 0)
        penalty = int(np.abs(d[wrong]).sum())
        require(best + penalty == reg, "weighted signs")
        numbers = None
        if ordered[0]["arms"][mode]["pred"] is not None:
            pred = np.concatenate([z["arms"][mode]["pred"] for z in ordered])
            numbers = compare(baseline, pred.tolist(), d.tolist())
            require(
                abs(numbers["candidate_mse"] - float(np.mean((pred - d) ** 2))) < 1e-12,
                "independent MSE",
            )
        lane = {}
        for k, z in lanes.items():
            b = z["arms"][mode]["first"]
            loss = sum(
                (z["long"] if take else z["short"])[i]
                for i, take in enumerate(q for t in b for q in (t, not t))
            )
            lane[k] = loss
        require(sum(lane.values()) == reg, "lane")
        ans[mode] = dict(
            loss=reg,
            errors=int(wrong.sum()),
            penalty=penalty,
            non_othello=sum(r for k, r in lane.items() if f.g.family(k) != "othello"),
            lane=lane,
            numeric=numbers,
        )
    return dict(
        pairs=len(d),
        nonzero=int((d != 0).sum()),
        positive=int((d > 0).sum()),
        negative=int((d < 0).sum()),
        zero_mse=float(np.mean(d**2)),
        best=best,
        fair=fair,
        arms=ans,
    )


def run(root):
    kit = f.c.ROOT / "kit_core.py"
    require(
        digest(kit) == KIT
        and digest(score.z.ROOT / "stream/records/manifest.json") == STREAM
        and digest(score.z.ROOT / "endpoints/endpoints.json") == ENDPOINTS,
        "pinned assets",
    )
    spec = importlib.util.spec_from_file_location("kit", kit)
    math = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(math)
    meta = fit_record(root)
    logs = root / "eval"
    logs.mkdir()
    out = dict(
        **DEV,
        source=digest(Path(__file__)),
        kit=KIT,
        train=digest(root / "weights/train.json"),
        stream=STREAM,
        endpoints=ENDPOINTS,
        metadata=meta,
        results={},
    )
    for m in f.c.MODELS:
        table = out["results"][m] = {}
        rows = score.load(m)
        for order in ("forward", "reverse"):
            lanes = {}
            odd = {}
            for k in f.c.LANES:
                data, odd[k] = f.by_lane(rows, k, order == "reverse")
                fold = meta["folds"][f.g.family(k)]
                lanes[k] = evaluate_lane(root / "weights", fold, data, k)
            dst = logs / (m + "_" + order + ".json")
            dst.write_text(json.dumps(lanes, allow_nan=False) + "\n")
            table[order] = dict(
                **totals(lanes, math.compare_vectors),
                raw=digest(dst),
                odd=odd,
                auto=sum(not x["active"] for x in rows),
            )
            q = table[order]
            require(
                q["auto"] + 2 * q["pairs"] + sum(odd.values()) == len(rows), "support"
            )
            print(
                m,
                order,
                q["pairs"],
                q["nonzero"],
                q["best"],
                q["fair"],
                {a: (z["loss"], z["non_othello"]) for a, z in q["arms"].items()},
                flush=True,
            )
    (logs / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
