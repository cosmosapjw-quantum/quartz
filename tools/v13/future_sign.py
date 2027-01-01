"""Train signed pair differences on previous exact rows. No 550010 outcomes here."""

from pathlib import Path
from statistics import fmean
import json
import sys
import numpy as np

from . import jan_gain as g, paid_product as b, online_model as model
from .paid_product import DEV, c, v, digest, require

MODES = ("u", "fixed", "likelihood", "reentry")
LABELS = ("selected", "both")
FAMILIES = sorted(set(map(g.family, c.LANES)))
PROTOCOL = "c705115bba9e032680360ea569c49626a8d9ad31abd263d9af8e4466b40c4b47"


def train_lanes(family):
    require(family in FAMILIES, "family")
    return [lane for lane in c.LANES if g.family(lane) != family]


def credit(buy_first, gain):
    require(buy_first in (0, 1) and gain in range(-2, 3), "purchase")
    return 2 * (2 * int(buy_first) - 1) * gain


def mask(x, mode):
    require(mode in MODES and x.shape[-1] == 3 and np.isfinite(x).all(), "features")
    return x * np.array([1, int(mode != "u"), int(mode not in ("u", "fixed"))])


def predict(z, a, h):
    return (np.tanh(z @ a.T) @ h.T).reshape(-1)


def play(rows, mode, decide):
    """The callback runs before even fetching the second prefix of a pair."""
    require(mode in MODES and len(rows) % 2 == 0, "stream")
    cal = c.calibration()
    bank = v.Gain()
    for row in cal:
        bank.release(v.features(row), v.changed(row), v.delta(row))
    mu = fmean(c.uncertainty(r["short"]) for r in cal)
    price = fmean(
        c.uncertainty(r["short"]) * float(bank.w @ bank.forecast(v.features(r)))
        for r in cal
    )
    fixed = bank.w.copy()
    wait = {}
    quotes = []
    buys = []
    margins = []
    for i, row in enumerate(rows):
        if i in wait:
            p, y = wait.pop(i)
            if mode == "likelihood":
                bank.w *= p if y else 1 - p
                bank.w /= bank.w.sum()
                bank.n += 1
            elif mode == "reentry":
                bank.update(p, y)
        r = row["obs"]
        require(
            set(r) == {"short", "legal", "moves"}
            and set(r["short"]) == set(b.FIELDS)
            and r["short"]["sims_total"] == 48
            and r["short"]["chosen_idx"] in r["legal"],
            "prefix",
        )
        q = bank.forecast(v.features(r))
        if i % 2 == 0:
            u = c.uncertainty(r["short"])
            static = u * float(fixed @ q)
            dynamic = u * float(bank.w @ q)
            x = mask(np.array([u - mu, static - price, dynamic - static]), mode)
            quotes.append(x)
            margin = u - mu if mode == "u" else dynamic - price
            margins.append(margin)
            first = bool(margin >= 0 if decide is None else decide(i // 2, x))
            buys.append(first)
            selected = first
        else:
            selected = not first
        if selected and mode in ("likelihood", "reentry"):
            action = row["action"]
            require(action in r["legal"], "selected action")
            wait[2 * (i // 2 + 2)] = (q, action != r["short"]["chosen_idx"])
    return np.array(quotes), np.array(buys), np.array(margins)


def by_lane(rows, k, reverse=False):
    live = [r for r in rows if r["lane"] == k and r["obs"]["short"]["sims_total"] == 48]
    if reverse:
        live.reverse()
    return live[: len(live) // 2 * 2], len(live) % 2


def examples(rows):
    rng = np.random.default_rng(540005)
    answer = {}
    for k in c.LANES:
        lane, odd = by_lane(rows, k)
        coin = rng.integers(2, size=len(lane) // 2)
        vals = []
        for j, first in enumerate(coin):
            z = lane[2 * j + 1 - int(first)]
            vals.append(credit(first, z["s"] - z["t"]))
        feat = {}
        for mode in MODES:
            x, flags, _ = play(lane, mode, lambda i, z: coin[i])
            require(np.array_equal(flags, coin), "assignment")
            feat[mode] = x
        # The full-information comparator is built separately.
        h = np.array([r["s"] - r["t"] for r in lane])
        answer[k] = dict(
            **feat,
            selected=np.array(vals, float),
            both=(h[::2] - h[1::2]).astype(float),
            coin=coin,
            odd=odd,
        )
    return answer


def fit(x, y):
    import torch
    from torch import nn

    torch.manual_seed(g.SEED)
    net = (
        nn.Sequential(
            nn.Linear(3, 28, bias=False), nn.Tanh(), nn.Linear(28, 1, bias=False)
        )
        .double()
        .cuda()
    )
    opt = torch.optim.Adam(net.parameters())
    X = torch.from_numpy(x).cuda()
    Y = torch.from_numpy(y).cuda()
    initial = net[0].weight.detach().cpu().numpy().copy()
    for _ in range(28):
        opt.zero_grad()
        loss = (net(X).flatten() - Y).square().mean()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        a, h = [z.detach().cpu().numpy() for z in net.parameters()]
        estimate = net(X).flatten().cpu().numpy()
    err = float(np.max(np.abs(estimate - predict(x, a, h))))
    step = float(np.max(np.abs(a - initial)))
    require(err < 1e-12 and step > 0, "CUDA")
    return (
        a,
        h,
        dict(parity=err, update=step, train_mse=float(np.mean((estimate - y) ** 2))),
    )


def train(root):
    import torch

    torch.set_num_threads(1)
    require(digest(root / "protocol.txt") == PROTOCOL, "plan")
    dest = root / "weights"
    dest.mkdir()
    src = c.ROOT / "replica"
    require(
        digest(src / "endpoints.json") == model.ANCHOR and digest(b.r.PANEL) == b.r.PIN,
        "source",
    )
    cases = list(map(json.loads, b.r.PANEL.read_text().splitlines()))
    rows = b.load(
        src, "Gen2-174", json.loads((src / "endpoints.json").read_text()), cases
    )
    obs = examples(rows)
    ftrain = dest / "features.npz"
    np.savez(ftrain, **{k + "_" + m: z for k, r in obs.items() for m, z in r.items()})
    out = dict(
        **DEV,
        protocol=PROTOCOL,
        source=digest(Path(__file__)),
        data=model.ANCHOR,
        panel=b.r.PIN,
        features=digest(ftrain),
        seed=g.SEED,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        folds={},
    )
    for fam in FAMILIES:
        keep = train_lanes(fam)
        pool = {m: np.concatenate([obs[k][m] for k in keep]) for m in (*MODES, *LABELS)}
        u = pool["u"][:, 0]
        beta = max(0.0, float(u @ pool["both"] / (u @ u)))
        stats = {}
        for label in LABELS:
            y = pool[label]
            for mode in MODES:
                name = fam + "_" + label + "_" + mode
                a, h, r = fit(pool[mode], y)
                path = dest / (name + ".npz")
                np.savez(path, a=a, h=h)
                stats[label + "_" + mode] = dict(**r, checkpoint=digest(path))
        out["folds"][fam] = dict(
            train=keep,
            beta=beta,
            pairs=len(u),
            nonzero={label: int(np.count_nonzero(pool[label])) for label in LABELS},
            fits=stats,
        )
    out["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "train.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(
        out["device"],
        out["peak_mib"],
        [(k, v["pairs"], v["nonzero"]) for k, v in out["folds"].items()],
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]))
