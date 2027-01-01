"""Actual previous K trial feasibility, not counterfactual gain or strength."""

from checkpoint149 import *
import numpy as np
from collections import Counter
from statistics import mean


def family(l):
    return (
        "gomoku"
        if l.startswith(("gomoku", "rapfi"))
        else "go"
        if l.startswith("go")
        else "chess"
        if l.startswith("chess")
        else l
    )


def features(z):
    # Only quantities known before candidate trial. No post-step costs or losses.
    a = z["proposed"]
    s = z["slope"]
    dn = z["dnorm"]
    h = z["curvature"]
    b = z["budget"]
    u = z["aux_before"]
    v = z["inner_before"]
    assert a > 0 and s > 0 and dn >= 0 and h > 0 and b >= 0
    return [
        a,
        math.log10(max(s, 1e-12)),
        math.log10(max(dn, 1e-12)),
        math.log10(max(h, 1e-12)),
        math.log10(max(b, 1e-12)),
        u,
        v,
        math.log10(max(s * a, 1e-12)),
        z["root_scale"],
        z["gamma"],
    ]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit(xs, ys):
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    mu = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    z = np.column_stack((np.ones(len(x)), (x - mu) / scale))
    w = np.zeros(z.shape[1])
    reg = np.diag([0.001] + [0.1] * (z.shape[1] - 1))

    # L2 regularized mean logistic loss, full deterministic Newton steps with damping.
    def obj(w):
        v = z @ w
        return float(np.mean(np.logaddexp(0, v) - y * v) + 0.5 * w @ reg @ w)

    for i in range(32):
        p = sigmoid(z @ w)
        g = z.T @ (p - y) / len(y) + reg @ w
        H = (z.T * (p * (1 - p))) @ z / len(y) + reg
        direction = np.linalg.solve(H, g)
        for a in (1.0, 0.5, 0.25, 0.125, 0.0):
            q = w - a * direction
            if obj(q) <= obj(w) + 1e-12:
                break
        if np.max(np.abs(q - w)) < 1e-9:
            w = q
            break
        w = q
    return dict(
        mean=mu.tolist(),
        scale=scale.tolist(),
        weights=w.tolist(),
        min=x.min(axis=0).tolist(),
        max=x.max(axis=0).tolist(),
        objective=obj(w),
        n=len(x),
        positive=int(y.sum()),
    )


def predict(model, z):
    x = np.asarray(features(z), dtype=np.float64)
    mu = np.asarray(model["mean"])
    sc = np.asarray(model["scale"])
    # Rectangular support of historical feature values, numerical tolerance only.
    support = bool(
        np.all(x >= np.asarray(model["min"]) - 1e-10)
        & np.all(x <= np.asarray(model["max"]) + 1e-10)
    )
    prob = float(sigmoid(np.r_[1.0, (x - mu) / sc] @ np.asarray(model["weights"])))
    return prob, support


def run():
    prev = ROOT / "docs/research/quartz_origin148_value_learning_20261204"
    path = ROOT.parent / "quartz_origin148_value_learning_run_20261204/VALUE148.jsonl"
    assert (
        sha(path)
        == read(prev / "TRAIN148.json")["value_sha"]
        == read(D / "DRIFT149.json")["historical_trial_sha"]
    )
    rows = [z for z in map(json.loads, path.open()) if z["arm"] == "K" and z["trials"]]
    assert len(rows) == 555 and all(
        len(z["trials"]) == 1 and z["proposed"] == z["trials"][0][0] for z in rows
    )
    ys = [int(z["trials"][0][4]) for z in rows]
    xs = [features(z) for z in rows]
    groups = [family(z["lane"]) for z in rows]
    results = {}
    all_predictions = []
    for f in sorted(set(groups)):
        train = [i for i, g in enumerate(groups) if g != f]
        test = [i for i, g in enumerate(groups) if g == f]
        model = fit([xs[i] for i in train], [ys[i] for i in train])
        pred = [predict(model, rows[i]) for i in test]
        zz = [(rows[i], ys[i], prob, support) for i, (prob, support) in zip(test, pred)]
        keep = [(z, y, p, s) for z, y, p, s in zz if not s or p > 0.5]
        gain = lambda z: (
            max(0.0, z["inner_before"] - z["inner_after"]) if z["trials"][0][4] else 0.0
        )
        results[f] = dict(
            n=len(test),
            positive=sum(ys[i] for i in test),
            brier=mean((p - y) ** 2 for z, y, p, s in zz),
            always_trial_brier=mean((1 - y) ** 2 for z, y, p, s in zz),
            skip=len(test) - len(keep),
            rejected_skipped=sum(not y for z, y, p, s in zz if s and p <= 0.5),
            accepted_skipped=sum(y for z, y, p, s in zz if s and p <= 0.5),
            in_support=sum(s for z, y, p, s in zz),
            gain_total=sum(gain(z) for z, y, p, s in zz),
            gain_retained=sum(gain(z) for z, y, p, s in keep),
        )
        for i, (prob, support) in zip(test, pred):
            all_predictions.append(
                dict(
                    lane=rows[i]["lane"],
                    seed=rows[i]["seed"],
                    step=rows[i]["step"],
                    prob=prob,
                    support=support,
                    actual=ys[i],
                )
            )
    model = fit(xs, ys)
    out = dict(
        source=sha(path),
        source_path=str(path.relative_to(ROOT.parent)),
        model=model,
        folds=results,
        predictions=all_predictions,
        scope="555 actually tried Origin148 K proposals, conditional observational feasibility; leave-one-game-family-out, final model on all historical train-only trials. Gate p>.5 in support, fallback K OOD. No outcome labels from 149, no counterfactual scale claim.",
    )
    write(D / "HISTORY149.json", out)
    print("HISTORY", model["n"], model["positive"], results, flush=True)


if __name__ == "__main__":
    run()
