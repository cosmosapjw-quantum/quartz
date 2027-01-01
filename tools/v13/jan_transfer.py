"""Frozen donor-only moment correction on delayed QUARTZ / CLIPR decisions."""

import argparse
from pathlib import Path
import json

import numpy as np

from . import deep_relations as rel
from . import deep_transfer as t
from . import fusion_value as v
from .dev_replay import GAMES, require

MODES = ("uniform", "likelihood", "reopen")
GAINS = np.arange(-2, 3, dtype=np.float64)
J = np.arange(28)
CELL = np.array([v.pair(z)[1] for z in rel.GRID])
PRIOR = {
    "relations": "ba50f357054794b8aa875a4274fc48554f9329e8bb690d97cbc3f2d3823dcce6",
    "alternate": "b3bc46cc0dfbda5d5b086c7ac87d6c4cc3161b56db155347d639cdec076a71be",
}


def project(raw, counts):
    """KL projection preserving odds, with Krichevsky-Trofimov margins."""
    require(
        raw.shape == counts.shape == (28, 4, 5)
        and np.all(np.isfinite(counts))
        and np.all(counts > 0)
        and np.all(raw > 0)
        and np.allclose(raw.sum(-1), 1),
        "interior tensors required",
    )
    rows = counts.sum(-1, keepdims=True)
    cols = counts.sum(1, keepdims=True)
    mass = raw * rows
    # Precision criterion only. Never return an unconverged table.
    for step in range(1, 10001):
        mass *= cols / mass.sum(1, keepdims=True)
        mass *= rows / mass.sum(-1, keepdims=True)
        error = max(
            float(abs(mass.sum(1, keepdims=True) / cols - 1).max()),
            float(abs(mass.sum(2, keepdims=True) / rows - 1).max()),
        )
        if error <= 64 * np.finfo(float).eps:
            require(np.all(mass > 0) and np.all(np.isfinite(mass)), "lost mass")
            return mass / rows, dict(iterations=step, max_rel=error)
    raise ValueError("KL projection did not converge")


def donors(lanes, family):
    train, _ = rel.games(family)
    require(all(GAMES[k] != family for k in train), "sibling leakage")
    return [r for k in train for r in lanes[k] if t.eligible(r["short"])]


def frozen(path, weight):
    import torch
    from torch.nn.functional import linear

    torch.set_num_threads(1)
    require(t.digest(path) == weight, "neural weight drift")
    w = torch.load(path, map_location="cpu", weights_only=True)
    z = 2 * torch.tensor(rel.GRID, dtype=torch.float32)[:, torch.tensor(rel.PAIRS)] - 1
    x = torch.cat([z, z.prod(-1, keepdim=True)], -1)
    h = linear(x, w["body.0.weight"], w["body.0.bias"]).tanh()
    logits = linear(h, w["body.2.weight"], w["body.2.bias"]) + w["bias"]
    grid = logits[..., 1:].double().softmax(-1).numpy()
    table = grid[np.stack([(CELL == k).argmax(0) for k in range(4)], 1), J[:, None]]
    require(
        np.allclose(grid, table[J, CELL], rtol=1e-14, atol=1e-15), "nonlocal readout"
    )
    return grid, table


def fit(lanes, f, info):
    rows = donors(lanes, f)
    train, test = rel.games(f)
    token = t.fingerprint(
        [[x["root"], int(v.changed(x)), x["a"] - x["b"]] for x in rows]
    )
    require(
        train == info["train"] and test == info["test"] and info["input"] == token,
        "fold drift",
    )
    bank = rel.sw.fit(rows)
    counts = bank.changed
    q = np.stack([bank.forecast(z) for z in rel.GRID])
    ck = counts / counts.sum(2, keepdims=True)
    grid, raw = frozen(t.BASE / "p1c/tmpwuwgz5au" / (f + ".pt"), info["weight"])
    proj, accuracy = project(raw, counts)
    tables = {"kt": ck, "kt_neural": raw, "projected": proj, "minimax": (ck + proj) / 2}
    # Keep the exact floating-point evaluation order for the historical controls.
    grid_dist = {k: m[J, CELL] for k, m in tables.items()}
    grid_dist["kt_neural"] = grid
    gain = {}
    for key, m in grid_dist.items():
        pos, neg = rel.split(m)
        gain[key] = pos - neg

    # Equal weighting of the 28 relations. All training flips are shared observations.
    def avg(m):
        return ((counts.sum(-1, keepdims=True) * m).sum((0, 1)) / counts.sum()).tolist()

    return (
        q,
        gain,
        dict(
            train=train,
            test=test,
            weight=info["weight"],
            input=token,
            n=len(rows),
            flips=info["flips"],
            signed_mass={k: avg(m) for k, m in tables.items()},
            **accuracy,
        ),
    )


def assign(q, mu, read, mode):
    """Order and transmission are explicit. read(i, arm) supplies one flip bit."""
    require(
        q.shape == mu.shape
        and q.shape[1:] == (2, 28)
        and mode in MODES
        and np.all((q > 0) & (q < 1))
        and np.isfinite(mu).all(),
        "decision inputs",
    )
    weights = np.full(28, 1 / 28)
    history = []
    chosen = []
    for i in range(len(q)):
        if i >= 2 and mode != "uniform":
            arm = chosen[i - 2]
            flipped = read(i - 2, arm)
            require(flipped in (0, 1), "bad feedback")
            pi = q[i - 2, arm]
            weights = weights * (pi if flipped else 1 - pi)
            weights /= weights.sum()
            if mode == "reopen":
                weights = v.share(weights, i - 1)
        history.append(weights.copy())
        s = [weights @ (a * b) for a, b in zip(q[i], mu[i], strict=True)]
        chosen.append(int(s[1] > s[0]))
    return np.asarray(chosen), np.asarray(history)


def replay(rows, q, gain, reference):
    active = [x for x in rows if t.eligible(x["short"])]
    active = active[: len(active) // 2 * 2]
    require(all(t.stats(x) for x in active), "unequal budget")
    X = np.array(
        [
            v.index(v.features({k: x[k] for k in ("short", "legal", "moves")}))
            for x in active
        ]
    )
    p = q[X].reshape(-1, 2, 28)
    out = {}

    def read(i, j):
        return int(v.changed(active[2 * i + j]))

    # Only chosen and matured flips enter decision state.
    for name, tab in gain.items():
        mu = tab[X].reshape(p.shape)
        for mode in MODES:
            pick, w = assign(p, mu, read, mode)
            out[name + "_" + mode] = (pick, w, mu)
    # After all decisions are frozen, score both arms.
    _, a, b, y = t.group(active)
    g = a - b
    useful = g[:, 0] != g[:, 1]
    summary = {}
    for name, (pick, w, mu) in out.items():
        scores = (w[:, None, :] * p * mu).sum(-1)
        cost = t.loss(a, b, pick)
        if name in ("kt_reopen", "kt_neural_reopen"):
            ref = reference["results"][name.removesuffix("_reopen")]
            require(
                ref["chosen"] == pick.tolist() and ref["regret"] == int(cost.sum()),
                "control drift",
            )
        if name.startswith("minimax_"):
            delta = np.stack(
                [
                    np.diff(
                        (w[:, None, :] * p * gain[z][X].reshape(p.shape)).sum(2), axis=1
                    ).ravel()
                    for z in ("kt", "projected")
                ]
            )
            losses = np.maximum(0, np.stack([delta.max(0), -delta.min(0)]))
            require(
                np.all(losses[pick, np.arange(len(pick))] <= losses.min(0) + 1e-14),
                "minimax error",
            )
        block_count = sum(r["short"]["gpu_blocks"] for r in active) + sum(
            active[2 * i + j]["long"]["gpu_blocks"] for i, j in enumerate(pick)
        )
        require(block_count == 3 * len(pick), "GPU block drift")
        delta = t.loss(a, b, out["kt_reopen"][0]) - cost
        summary[name] = dict(
            regret=int(cost.sum()),
            chosen="".join(map(str, pick)),
            useful_correct=int(((pick == g.argmax(1)) & useful).sum()),
            mean_gain=float(scores.mean()),
            negative_predictions=int((scores < 0).sum()),
            gain_mse=float(np.mean((scores - g) ** 2)),
            change_vs_kt=[int((np.sign(delta) == k).sum()) for k in (1, 0, -1)],
        )
    return dict(
        n=len(active),
        eligible=len([x for x in rows if t.eligible(x["short"])]),
        sims=224 * len(g),
        gpu_blocks=3 * len(g),
        flips=int(y.sum()),
        useful=int(useful.sum()),
        gain=int(g.sum()),
        roots=t.fingerprint([r["root"] for r in active]),
        oracle=int(a.sum() - g.max(1).sum()),
        results=summary,
    )


def aggregate(lanes):
    out = {}
    for method in next(iter(lanes.values()))["results"]:
        totals = {k: x["results"][method]["regret"] for k, x in lanes.items()}
        average = {}
        for f in sorted({GAMES[k] for k in lanes}):
            average[f] = float(
                np.mean([totals[k] / x["n"] for k, x in lanes.items() if GAMES[k] == f])
            )
        out[method] = dict(
            regret=sum(totals.values()),
            family=average,
            macro=sum(average.values()) / len(average),
            changes=np.sum(
                [x["results"][method]["change_vs_kt"] for x in lanes.values()], axis=0
            ).tolist(),
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    docs = {}
    for name, sha in PRIOR.items():
        path = t.cap.OUT / (name + ".json")
        require(t.digest(path) == sha, "changed baseline")
        docs[name] = json.loads(path.read_text())
    a, am = t.load("p1a", t.A, "Gen2-174")
    b, bm = t.load("p1b", rel.sw.B, "Combo171")
    folds = {}
    results = {"Gen2-174": {}, "Combo171": {}}
    for f, info in docs["relations"]["folds"].items():
        q, gain, train = fit(a, f, info)
        folds[f] = train
        for k in train["test"]:
            for label, x, ref in (
                ("Gen2-174", a, "relations"),
                ("Combo171", b, "alternate"),
            ):
                results[label][k] = replay(x[k], q, gain, docs[ref]["lanes"][k])
            require(
                results["Gen2-174"][k]["roots"] == results["Combo171"][k]["roots"],
                "misaligned roots",
            )
    total = {m: aggregate(lanes) for m, lanes in results.items()}
    obj = dict(
        **t.DEV,
        post_hoc=True,
        source=t.digest(Path(__file__)),
        prior=PRIOR,
        raw=[am["raw"], bm["raw"]],
        panel=t.cap.EXPECTED,
        delay=2,
        train_on="Gen2-174",
        folds=folds,
        results=results,
        total=total,
    )
    with args.output.open("x") as file:
        file.write(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    for label, part in total.items():
        for tag, vv in part.items():
            print(
                label,
                tag,
                vv["regret"],
                round(vv["macro"], 6),
                [lane["results"][tag]["regret"] for lane in results[label].values()],
                vv["changes"],
            )


if __name__ == "__main__":
    main()
