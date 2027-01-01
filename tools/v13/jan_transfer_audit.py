"""Post-hoc level vs order decomposition. One correction estimated entirely on donor data."""

from pathlib import Path
import json
import argparse
import numpy as np
from . import jan_transfer as j

t = j.t
v = j.v


def offset(short_scores, donor_gain):
    t.require(
        short_scores.ndim == 1
        and donor_gain.shape == short_scores.shape
        and short_scores.size
        and np.isfinite(short_scores).all()
        and np.isfinite(donor_gain).all(),
        "invalid donor rows",
    )
    return float(np.mean(donor_gain - short_scores))


def trajectory(p, mu, ids, marg, read, tiebreak=False):
    """A fresh CLIPR trajectory. No unselected outcomes are accessible via the callback."""
    w = np.full(28, 1 / 28)
    selected = []
    values = []
    for i in range(len(p)):
        if i >= 2:
            j = selected[i - 2]
            pi = p[i - 2, j]
            w = w * (pi if read(i - 2, j) else 1 - pi)
            w = ((i - 1) * w / w.sum() + 1 / 28) / i
        s = [w @ (p[i, k] * mu[i, k]) for k in (0, 1)]
        if ids[i, 0] == ids[i, 1]:
            t.require(s[0] == s[1], "features disagree")
            pick = int(tiebreak and marg[i, 1] > marg[i, 0])
        else:
            pick = int(s[1] > s[0])
        values.append(s)
        selected.append(pick)
    return np.array(selected), np.array(values)


def evaluate(rows, prior, gain, beta, ref):
    eligible = [r for r in rows if t.eligible(r["short"])]
    active = eligible[: len(eligible) // 2 * 2]
    t.require(t.fingerprint([r["root"] for r in active]) == ref["roots"], "panel drift")
    prefixes = [{k: r[k] for k in ("short", "moves", "legal")} for r in active]
    ids = np.array([v.index(v.features(r)) for r in prefixes]).reshape(-1, 2)
    marg = np.array([t.margin(r) for r in prefixes]).reshape(-1, 2)
    p = prior[ids]

    def read(i, arm):
        return v.changed(active[2 * i + arm])

    computations = {
        "margin": (marg.argmax(1), None),
        "anti_flip": trajectory(p, -np.ones_like(p), ids, marg, read),
        "kt": trajectory(p, gain["kt"][ids], ids, marg, read),
        "kt_tie": trajectory(p, gain["kt"][ids], ids, marg, read, True),
        "kt_neural": trajectory(p, gain["kt_neural"][ids], ids, marg, read),
        "projected": trajectory(p, gain["projected"][ids], ids, marg, read),
        "minimax": trajectory(p, gain["minimax"][ids], ids, marg, read),
    }
    # Reverse within every pair before any assignment, then map back to canonical arms.
    for tag in ("kt", "kt_tie"):
        idx = ids[:, ::-1]
        arms, s = trajectory(
            prior[idx],
            gain["kt"][idx],
            idx,
            marg[:, ::-1],
            lambda i, arm: read(i, 1 - arm),
            tag == "kt_tie",
        )
        computations[tag + "_swapped"] = (1 - arms, s[:, ::-1])
    old, scores = computations["kt_neural"]
    adjusted = scores + beta
    t.require(np.array_equal(adjusted.argmax(1), old), "floating point rank change")
    computations["centered"] = (old, adjusted)
    _, a, b, _ = t.group(active)
    g = a - b
    diff = g[:, 0] != g[:, 1]
    collision = ids[:, 0] == ids[:, 1]
    report = {}
    for tag, (chosen, s) in computations.items():
        costs = t.loss(a, b, chosen)
        if tag in gain:
            previous = ref["results"][tag + "_reopen"]
            t.require(
                previous["chosen"] == "".join(map(str, chosen))
                and previous["regret"] == int(costs.sum()),
                "fresh replay mismatch",
            )
        # Independent score by action, without the delta identity.
        total = sum(
            int(r["b"] if chosen[i // 2] == i % 2 else r["a"])
            for i, r in enumerate(active)
        )
        t.require(total == int(costs.sum()), "oracle accounting")
        blocks = sum(r["short"]["gpu_blocks"] for r in active) + sum(
            active[2 * i + arm]["long"]["gpu_blocks"] for i, arm in enumerate(chosen)
        )
        t.require(blocks == 3 * len(chosen), "blocks")
        baseline = "kt_swapped" if tag.endswith("_swapped") else "kt"
        refdelta = t.loss(a, b, computations[baseline][0]) - costs
        changes = chosen != computations[baseline][0]
        report[tag] = dict(
            chosen="".join(map(str, chosen)),
            regret=total,
            change_vs_kt=[int((np.sign(refdelta) == z).sum()) for z in (1, 0, -1)],
            switched_off_collision=int((changes & ~collision).sum()),
            switched_collision=int((changes & collision).sum()),
            matched_nn=int((chosen == old).sum()),
            matched_nn_useful=int(((chosen == old) & diff).sum()),
        )
        if s is not None and tag != "anti_flip":
            report[tag].update(
                negative=int((s < 0).sum()),
                mse=float(((s - g) ** 2).mean()),
                mean=float(s.mean()),
                outside=int((np.abs(s) > 2).sum()),
            )
    return dict(
        n=len(active),
        gain=int(g.sum()),
        useful=int(diff.sum()),
        collision=int(collision.sum()),
        useful_collision=int((collision & diff).sum()),
        results=report,
    )


def summarize(lanes):
    table = j.aggregate(lanes)
    n = sum(x["n"] for x in lanes.values())
    for k, r in table.items():
        if "mse" in next(iter(lanes.values()))["results"][k]:
            r.update(
                negative=sum(z["results"][k]["negative"] for z in lanes.values()),
                outside=sum(z["results"][k]["outside"] for z in lanes.values()),
                mse=sum(z["results"][k]["mse"] * z["n"] for z in lanes.values()) / n,
                mean=sum(z["results"][k]["mean"] * z["n"] for z in lanes.values()) / n,
            )
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    t.require(
        t.digest(args.input)
        == "f1e3b8367b9860fb4569f4d0620ceeb9a15e17191cfc45de03294043386257f5",
        "unpinned report",
    )
    t.require(
        data["source"] == t.digest(Path(j.__file__)) and data["prior"] == j.PRIOR,
        "input",
    )
    a, _ = t.load("p1a", t.A, "Gen2-174")
    b, _ = t.load("p1b", j.rel.sw.B, "Combo171")
    folds = {}
    results = {"Gen2-174": {}, "Combo171": {}}
    for f, info in data["folds"].items():
        p, gain, proof = j.fit(a, f, info)
        t.require(proof == info, "fit")
        rows = j.donors(a, f)
        ids = [v.index(v.features(z)) for z in rows]
        prediction = (p[ids] * gain["kt_neural"][ids]).mean(1)
        response = np.array([r["a"] - r["b"] for r in rows])
        beta = offset(prediction, response)
        folds[f] = dict(
            offset=beta,
            forecast=float(prediction.mean()),
            observed=float(response.mean()),
        )
        for k in info["test"]:
            for name, db in (("Gen2-174", a), ("Combo171", b)):
                results[name][k] = evaluate(
                    db[k], p, gain, beta, data["results"][name][k]
                )
    total = {n: summarize(m) for n, m in results.items()}
    output = dict(
        **t.DEV,
        post_hoc=True,
        primary=t.digest(args.input),
        source=t.digest(Path(__file__)),
        folds=folds,
        results=results,
        total=total,
    )
    with args.output.open("x") as stream:
        stream.write(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for m, table in total.items():
        for k, z in table.items():
            print(
                m,
                k,
                z["regret"],
                round(z["macro"], 6),
                z["changes"],
                z.get("negative"),
                z.get("mse"),
                z.get("mean"),
            )
        print(
            "useful, collisions, useful collisions, anti-flip matches, useful anti-flip matches",
            [
                sum(r[key] for r in results[m].values())
                for key in ("useful", "collision", "useful_collision")
            ],
            [
                sum(r["results"]["anti_flip"][key] for r in results[m].values())
                for key in ("matched_nn", "matched_nn_useful")
            ],
        )


if __name__ == "__main__":
    main()
