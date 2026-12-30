"""A delayed, reversible CLIPR readout for QUARTZ. No search authority."""

import json
import tempfile
import itertools
import time
from pathlib import Path
import numpy as np
from .fusion_queries import d, signals, ttt_regret
from .fusion_reader import DOC

PAIRS = np.array(list(itertools.combinations(range(8), 2)))
RAW = "659dc5e5544658d203bb51834ff7943106b723495f2fdd03fc57289a7f7ec489"
MODES = (
    "base",
    "direct",
    "fixed",
    "reopen",
    "transport",
    "mlp",
    "neural_fixed",
    "neural",
)
SEED = 301230001


def share(w, n):
    return (n * w + 1 / len(w)) / (n + 1)


def schedule(scores):
    d.require(len(scores) % 2 == 0, "pair required")
    return [t + int(scores[t + 1] > scores[t]) for t in range(0, len(scores), 2)]


def codes(x):
    return x[:, PAIRS[:, 0]] * 2 + x[:, PAIRS[:, 1]]


def online(x, y, prior, model, selective=False):
    """Read label j only at j+2. In selective mode release the selected row of a pair at the first fully matured pair boundary."""
    d.require(model in MODES and len(y) == len(x) == len(prior), "scope")
    n = len(x)
    d.require(not selective or n % 2 == 0, "odd pair")
    if model == "mlp":
        return prior[:, 0].copy(), 0
    c = codes(x)
    if model == "base":
        c = np.zeros((n, 1), dtype=int)
    if model == "direct":
        c = (x @ (1 << np.arange(8)))[:, None]
    bank = c.shape[1]
    inds = np.arange(bank)
    total = np.zeros((bank, 256 if model == "direct" else 4))
    pos = np.zeros_like(total)
    w = np.full(bank, 1.0 / bank)
    out = np.zeros(n)
    quotes = np.empty((n, bank))
    switches = seen = 0
    for t in range(n):
        # The second item in each batch must also have aged by two positions.
        j = t - 2
        if selective:
            j = (t - 4 + int(out[t - 3] > out[t - 4])) if t >= 4 and t % 2 == 0 else -1
        if j >= 0:
            z = y[j]
            d.require(z in (0, 1), "label")
            seen += 1
            if bank > 1:
                old = int(np.argmax(w))
                likelihood = quotes[j] if z else 1 - quotes[j]
                w *= likelihood
                w /= w.sum()
                if model in ("reopen", "neural"):
                    w = share(w, seen)
                switches += int(old != np.argmax(w))
            total[inds, c[j]] += 1
            pos[inds, c[j]] += z
        if model in ("neural", "neural_fixed", "transport"):
            p = prior[t]
        else:
            p = (pos[inds, c[t]] + 0.5) / (total[inds, c[t]] + 1.0)
        quotes[t] = p
        out[t] = w @ p
    d.require(
        np.all(np.isfinite(out)) and np.all((out > 0) & (out < 1)), "invalid forecasts"
    )
    return out, switches


def fit(x, y, folder, fam):
    import torch
    from torch import nn

    # Common representation of the four states of each pair, direct saturated control.
    table = np.empty((28, 4))
    c = codes(x)
    for k in range(28):
        table[k] = (np.bincount(c[:, k], weights=y, minlength=4) + 0.5) / (
            np.bincount(c[:, k], minlength=4) + 1
        )
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    source = torch.tensor(x, dtype=torch.float32) * 2 - 1
    targets = torch.tensor(y, dtype=torch.float32)

    # One vectorised bank, all heads share the readout map; each receives only its own pair.
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.direct = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
            self.pair = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
            self.offset = nn.Parameter(torch.zeros(28))
            self.register_buffer("pairs", torch.tensor(PAIRS))

        def forward(self, t):
            a = t[:, self.pairs]
            h = torch.cat([a, a.prod(-1, keepdim=True)], -1)
            return self.direct(t).ravel(), self.pair(h).squeeze(-1) + self.offset

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    t = time.process_time_ns()
    for epoch in range(5):
        for idx in torch.randperm(len(y)).split(64):
            direct, heads = net(source[idx])
            z = targets[idx]
            loss = nn.functional.binary_cross_entropy_with_logits(
                direct, z
            ) + nn.functional.binary_cross_entropy_with_logits(
                heads, z[:, None].expand_as(heads)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    elapsed = time.process_time_ns() - t
    file = folder / (fam + ".pt")
    torch.save(net.state_dict(), file)
    # Inference lookup over the entire finite input alphabet, independent of test frequencies.
    grid = (
        torch.tensor((np.arange(256)[:, None] >> np.arange(8)) & 1, dtype=torch.float32)
        * 2
        - 1
    )
    with torch.no_grad():
        expected = net(grid)
        second = Net()
        second.load_state_dict(torch.load(file, weights_only=True), strict=True)
        a, b = second(grid)
        d.require(
            torch.equal(a, expected[0]) and torch.equal(b, expected[1]),
            "state mismatch",
        )
        return (
            table,
            a.sigmoid().double().numpy()[:, None],
            b.sigmoid().double().numpy(),
            dict(
                sha=d.digest(file),
                cpu_training_ns=elapsed,
                n=len(y),
                seed=SEED,
                input_sha256=d.fingerprint([x.tolist(), y.tolist()]),
                reloaded=True,
            ),
        )


def streams(raw):
    d.require(
        d.digest(raw) == RAW == json.loads((DOC / "capture.json").read_text())["raw"],
        "frozen pairs",
    )
    lanes = {lane: [] for lane in d.GAMES}
    for r in map(json.loads, raw.read_text().splitlines()):
        if r["short"]["blocks"] == 2:
            lanes[r["lane"]].append(r)
    d.require(sum(map(len, lanes.values())) == 1665, "coverage")
    return lanes


def materialize(rows):
    x = np.array([signals(r["short"], len(r["legal"]), len(r["moves"])) for r in rows])
    y = np.array(
        [int(r["short"]["chosen_idx"] != r["long"]["chosen_idx"]) for r in rows]
    )
    return x, y


def measure(rows, p):
    reg = np.array(
        [
            [ttt_regret(r["moves"], r[k]["chosen_idx"]) for k in ("short", "long")]
            for r in rows
        ]
    )
    ii = schedule(p)
    gain = reg[:, 0] - reg[:, 1]
    return dict(
        n_long=len(ii),
        saved=int(gain[ii].sum()),
        regret=int(reg[:, 0].sum() - gain[ii].sum()),
        fixes=int((gain[ii] > 0).sum()),
        simulations=sum(r["short"]["sims_total"] for r in rows)
        + sum(rows[j]["long"]["sims_total"] for j in ii),
        selected=[rows[j]["i"] for j in ii],
    )


def run():
    folder = Path(tempfile.mkdtemp(dir=d.OUT / "fusion/observer"))
    print(folder, flush=True)
    raw = d.OUT / "fusion/bridge/tmpxjpzkr0b/raw.jsonl"
    lanes = streams(raw)
    result = dict(
        **d.DEV,
        raw=RAW,
        source=d.digest(Path(__file__)),
        delay=2,
        folds={},
        lanes={},
        ttt={},
        macro={},
    )
    trace = []
    vectors = dict(reference=[], baseline=[], candidate=[])
    for fam in sorted(set(d.GAMES.values())):
        others = [lane for lane in lanes if d.GAMES[lane] != fam]
        tx, ty = materialize([r for lane in others for r in lanes[lane]])
        table, mlp, nn, fitlog = fit(tx, ty, folder, fam)
        result["folds"][fam] = dict(**fitlog, train_lanes=others)
        for lane, rows in lanes.items():
            if d.GAMES[lane] != fam:
                continue
            x, y = materialize(rows)
            ids = x @ (1 << np.arange(8))
            pred = {}
            per = result["lanes"][lane] = dict(n=len(y), flips=int(y.sum()), metrics={})
            for model in MODES:
                prior = nn[ids]
                if model == "transport":
                    prior = table[np.arange(28), codes(x)]
                if model == "mlp":
                    prior = mlp[ids]
                t = time.process_time_ns()
                p, switch = online(x, y, prior, model)
                ns = time.process_time_ns() - t
                pred[model] = p
                per["metrics"][model] = dict(
                    brier=float(np.mean((p - y) ** 2)),
                    nats=float(-np.log(np.where(y, p, 1 - p)).mean()),
                    switches=switch,
                    loop_ns=ns,
                )
                if lane == "tictactoe":
                    # Recompute from scratch using only labels that this schedule actually bought.
                    q, _ = online(x, y, prior, model, True)
                    result["ttt"][model] = measure(rows, q)
            if lane == "tictactoe":
                gap = [
                    sorted(
                        [v for a, v in r["short"]["visit_probs"]] + [0.0], reverse=True
                    )[:2]
                    for r in rows
                ]
                result["ttt"]["narrow_margin"] = measure(rows, [b - a for a, b in gap])
                result["ttt"]["first"] = measure(rows, [0.0] * len(rows))
                result["ttt"]["oracle"] = measure(
                    rows,
                    [
                        ttt_regret(r["moves"], r["short"]["chosen_idx"])
                        - ttt_regret(r["moves"], r["long"]["chosen_idx"])
                        for r in rows
                    ],
                )
            for i, r in enumerate(rows):
                trace.append(
                    dict(
                        lane=lane,
                        i=r["i"],
                        x=x[i].tolist(),
                        y=int(y[i]),
                        p={k: float(v[i]) for k, v in pred.items()},
                    )
                )
            for k, v in (
                ("reference", y),
                ("baseline", pred["transport"]),
                ("candidate", pred["neural"]),
            ):
                vectors[k].extend(v.tolist())
    for k in MODES:

        def avg(lane):
            return result["lanes"][lane]["metrics"][k]["brier"]

        family = {
            fam: float(np.mean([avg(lane) for lane in lanes if d.GAMES[lane] == fam]))
            for fam in result["folds"]
        }
        result["macro"][k] = dict(
            brier=float(np.mean(list(family.values()))), family=family
        )
    for name, v in (("predictions", trace), ("vectors", vectors)):
        dest = folder / (name + ".json")
        dest.write_text(d.encode(v))
        result[name] = d.digest(dest)
    (folder / "observer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print([(k, round(v["brier"], 6)) for k, v in result["macro"].items()])
    print([(k, v["regret"]) for k, v in result["ttt"].items()])


if __name__ == "__main__":
    run()
