"""Identical leave-family-out evidence, paired readouts, signed outcomes."""

from pathlib import Path
import tempfile
import json
from time import process_time_ns as clock
import numpy as np
from . import deep_transfer as t
from . import deep_reopen as sw
from . import fusion_value as v
from .fusion_observer import PAIRS, SEED
from .dev_replay import GAMES

GRID = (np.arange(256)[:, None] >> np.arange(8)) & 1


def games(f):
    tr = [k for k in t.LANES if GAMES[k] != f]
    te = [k for k in t.LANES if GAMES[k] == f]
    t.require(
        bool(te) and not ({GAMES[k] for k in te} & {GAMES[k] for k in tr}), "fold"
    )
    return tr, te


def split(c):
    t.require(
        c.shape[-1] == 5 and np.all(c >= 0) and np.allclose(c.sum(-1), 1),
        "invalid conditional distribution",
    )
    return c @ np.array([0, 0, 0, 1, 2]), c @ np.array([2, 1, 0, 0, 0])


def fit(rows, path):
    import torch
    from torch import nn
    from torch.nn import functional as fn

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    start = clock()
    bank = sw.fit(rows)
    prior = np.stack([bank.forecast(z) for z in GRID])
    mass = np.stack([bank.changed[v.pair(z)] for z in GRID])
    c = mass / mass.sum(-1, keepdims=True)
    direct_ns = clock() - start
    ids = torch.tensor([v.index(v.features(r)) for r in rows])
    flips = torch.tensor([int(v.changed(r)) for r in rows], dtype=torch.float32)
    gain = torch.tensor([r["a"] - r["b"] + 2 for r in rows], dtype=torch.long)
    t.require(torch.all((flips > 0) | (gain == 2)).item(), "unchanged gain")
    z = 2 * torch.tensor(GRID, dtype=torch.float32)[:, torch.tensor(PAIRS)] - 1
    xg = torch.cat([z, z.prod(-1, keepdim=True)], -1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 6))
            self.bias = nn.Parameter(torch.zeros(28, 6))

        def forward(self, x):
            return self.body(x) + self.bias

    start = clock()
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    setup = clock() - start
    start = clock()
    losses = []
    for _ in range(5):
        for j in torch.randperm(len(rows)).split(64):
            out = model(xg[ids[j]])
            y = flips[j, None].expand(-1, 28)
            ce = fn.binary_cross_entropy_with_logits(out[..., 0], y, reduction="none")
            cond = fn.cross_entropy(
                out[..., 1:].transpose(1, 2),
                gain[j, None].expand(-1, 28),
                reduction="none",
            )
            loss = (ce + y * cond).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
    with torch.no_grad():
        q = model(xg)
        neural_ns = clock() - start
        torch.save(model.state_dict(), path)
        clone = Net()
        clone.load_state_dict(torch.load(path, weights_only=True))
        t.require(torch.equal(clone(xg), q) and np.isfinite(losses).all(), "checkpoint")
        p = q[..., 0].double().sigmoid().numpy()
        cnet = q[..., 1:].double().softmax(-1).numpy()
    meta = dict(
        n=len(rows),
        flips=int(flips.sum()),
        improved=int((gain > 2).sum()),
        harmed=int((gain < 2).sum()),
        init_ns=setup,
        kt_ns=direct_ns,
        neural_ns=neural_ns,
        seed=SEED,
        steps=len(losses),
        reloaded=True,
        first=losses[0],
        last=losses[-1],
        weight=t.digest(path),
        input=t.fingerprint(
            [[r["root"], int(v.changed(r)), r["a"] - r["b"]] for r in rows]
        ),
    )
    return prior, c, p, cnet, meta


def evaluate(rows, prior, c, nn, cnet):
    active = rows[: len(rows) // 2 * 2]
    x, a, b, y = t.group(active)
    ids = np.array([v.index(z) for z in x])
    result = {}
    for name, q, dist in (
        ("kt_flip", prior, None),
        ("neural_flip", nn, None),
        ("kt", prior, c),
        ("neural", nn, cnet),
        ("neural_kt", nn, c),
        ("kt_neural", prior, cnet),
    ):
        pos, neg = (
            split(dist) if dist is not None else (np.ones_like(q), np.zeros_like(q))
        )
        mean = pos - neg
        p = q[ids].reshape(-1, 2, 28)
        mu = mean[ids].reshape(-1, 2, 28)
        start = clock()
        j, h = t.run(p, mu, y, "reopen")
        cost = clock() - start
        estimate = np.sum(h[:, None, :] * p, axis=-1)
        risk = np.sum(h[:, None, :] * p * mu, axis=-1)
        result[name] = dict(
            regret=int(t.loss(a, b, j).sum()),
            brier=float(np.mean((estimate - y) ** 2)),
            cpu_ns=cost,
            chosen=j.tolist(),
            gain_mse=float(np.mean((a - b - risk) ** 2)) if dist is not None else None,
        )
    return dict(
        n=len(active),
        sims=224 * len(a),
        oracle=int(a.sum() - (a - b).max(1).sum()),
        results=result,
    )


def main():
    out = Path(tempfile.mkdtemp(dir=t.BASE / "p1c"))
    print(out, flush=True)
    lanes, m = t.load("p1a", t.A, "Gen2-174")
    active = {
        k: [r for r in rows if t.eligible(r["short"])] for k, rows in lanes.items()
    }
    folds = {}
    results = {}
    for f in sorted({GAMES[k] for k in lanes}):
        tr, te = games(f)
        a = [r for k in tr for r in active[k]]
        prior, c, p, cn, info = fit(a, out / (f + ".pt"))
        folds[f] = dict(train=tr, test=te, **info)
        for k in te:
            results[k] = evaluate(active[k], prior, c, p, cn)
            print(
                k,
                {key: w["regret"] for key, w in results[k]["results"].items()},
                flush=True,
            )
    totals = {}
    for key in results["hex5"]["results"]:
        w = [r["results"][key] for r in results.values()]
        macro = {}
        for label in ("brier", "regret"):
            vals = []
            for f, z in folds.items():
                vals.append(
                    np.mean(
                        [
                            results[k]["results"][key][label]
                            / (results[k]["n"] if label == "regret" else 1)
                            for k in z["test"]
                        ]
                    )
                )
            macro[label] = float(np.mean(vals))
        totals[key] = dict(
            regret=sum(o["regret"] for o in w),
            ns=sum(o["cpu_ns"] for o in w),
            macro=macro,
        )
    report = dict(
        **t.DEV,
        source=t.digest(Path(__file__)),
        capture=m["raw"],
        folds=folds,
        lanes=results,
        totals=totals,
    )
    (out / "relations.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )
    print(totals)


if __name__ == "__main__":
    main()
