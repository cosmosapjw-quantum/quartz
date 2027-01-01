"""One fixed neural observer for signed gains. Offline, unequal-cost replay only."""

import argparse
from pathlib import Path
import json
import numpy as np
from . import jan_independent as v

TRAIN = "tree/tmpr85d62b8"
PINS = {
    TRAIN: v.MANIFESTS[TRAIN],
    "stream/Gen2-174-8gngwovu": "2bea455a24241c85924494dcb86bd5bb9ae95590cdf3725e04fcac889e1ab350",
    "stream/Combo171-ahchi968": "1536c9c7f6bdcca18e1066c386266df9d5361795f676e1ba19bd49c410c2f509",
}
PLAN = "23250c5401fab40bf5996de7d6ed7eb3e362e1bd5e8bfe7500694e7bd86930fa"
METHODS = ("short", "long", "mean", "kt", "raw", "centered")
SEED = 4107001


def family(k):
    v.check(k in v.LANES, "unknown game")
    return "othello" if k.startswith("othello") else k


def split(f):
    test = [k for k in v.LANES if family(k) == f]
    v.check(bool(test), "unknown family")
    return [k for k in v.LANES if family(k) != f], test


def features(row, pre):
    return np.eye(4)[
        v.keys({"moves": row["moves"], "legal": row["legal"]}, pre)[1]
    ].reshape(-1)


def read(root, name):
    folder = root / name
    meta = folder / "manifest.json"
    v.check(v.digest(meta) == PINS[name], "manifest")
    meta = json.loads(meta.read_text())
    panel = root / (
        "panel/six/panel.jsonl" if name == TRAIN else "eight/new/panel.jsonl"
    )
    v.check(meta["panel"] == v.digest(panel), "panel")
    cases = {k: [] for k in v.LANES}
    for row in map(json.loads, panel.read_text().splitlines()):
        cases[row["lane"]].append(row)
    data = {}
    for k in v.LANES:
        refs = {"short": {}, "long": {}}
        for r in v.load_file(folder, meta, k):
            if r["kind"] in refs:
                tbl = refs[r["kind"]]
                v.check(r["i"] not in tbl and r["lane"] == k, "identity")
                tbl[r["i"]] = r["actual"]
        pre, end = refs.values()
        ix = [i for i, a in pre.items() if (a["blocks"], a["sims_total"]) == (2, 32)]
        if name == TRAIN:
            ix = ix[: len(ix) // 2 * 2]
        else:
            v.check(len(ix) == 128, "stream support")
        v.check(ix == list(end) and list(pre) == list(range(len(pre))), "order")
        raw = cases[k]
        x = []
        y = []
        flips = []
        for i in ix:
            a = pre[i]
            b = end[i]
            v.check(b["sims_total"] == 160 and b["work"] == a["work"], "suffix")
            x.append(features(raw[i], a))
            y.append(v.loss(raw[i], a) - v.loss(raw[i], b))
            flips.append(a["chosen_idx"] != b["chosen_idx"])
        data[k] = dict(
            x=np.stack(x),
            y=np.array(y, dtype=float),
            flip=np.array(flips),
            arrivals=len(pre),
            sims=sum(a["sims_total"] for a in pre.values()),
            regret=sum(v.loss(raw[i], a) for i, a in pre.items()),
        )
    return data


def kt(x, flip, y):
    v.check(np.all(y[~flip] == 0), "gain without action change")
    count = x.sum(0)
    count_flip = x[flip].sum(0)
    prob = (count_flip + 0.5) / (count + 1)
    return prob, prob * ((x.T @ y) / (count_flip + 2.5))


def scores(x, p, u, mu, delta, avg):
    probability = x @ p / 28
    return dict(
        mean=np.full(len(x), avg),
        kt=x @ u / 28,
        raw=probability * mu,
        centered=probability * (mu + delta),
    )


def stats(d, s):
    out = {}
    for name in METHODS:
        if name in ("short", "long"):
            buy = np.full(len(d["y"]), name == "long")
        else:
            v.check(
                s[name].shape == d["y"].shape and np.isfinite(s[name]).all(), "score"
            )
            buy = s[name] > 0
        n = int(buy.sum())
        out[name] = dict(
            bought=n,
            regret=d["regret"] - int(d["y"][buy].sum()),
            sims=d["sims"] + 128 * n,
        )
        if name in s:
            out[name].update(
                mse=float(np.mean((s[name] - d["y"]) ** 2)),
                bias=float(np.mean(s[name] - d["y"])),
                outside=int((np.abs(s[name]) > 2).sum()),
            )
    return out


def summarize(lanes):
    total = {}
    for name in METHODS:
        m = {
            key: sum(d["results"][name][key] for d in lanes.values())
            for key in ("sims", "bought", "regret")
        }
        if name not in ("short", "long"):
            for key in ("mse", "bias"):
                m[key] = sum(
                    d["results"][name][key] * d["eligible"] for d in lanes.values()
                ) / sum(d["eligible"] for d in lanes.values())
            m["outside"] = sum(d["results"][name]["outside"] for d in lanes.values())
        m["family"] = {
            f: float(
                np.mean(
                    [
                        lanes[k]["results"][name]["regret"] / lanes[k]["arrivals"]
                        for k in split(f)[1]
                    ]
                )
            )
            for f in sorted(set(map(family, lanes)))
        }
        m["macro"] = sum(m["family"].values()) / len(m["family"])
        total[name] = m
    return total


def fit(data, f, out):
    import torch
    from torch import nn

    train, test = split(f)
    x, flip, y = [
        np.concatenate([data[k][a] for k in train]) for a in ["x", "flip", "y"]
    ]
    p, u = kt(x, flip, y)
    v.check(flip.any(), "no changes")
    torch.manual_seed(SEED)

    def net():
        return nn.Sequential(nn.Linear(112, 28), nn.Tanh(), nn.Linear(28, 1)).double()

    model = net().cuda()
    opt = torch.optim.Adam(model.parameters())
    X = torch.from_numpy(x[flip]).cuda()
    Y = torch.from_numpy(y[flip]).cuda()
    for _ in range(28):
        opt.zero_grad()
        loss = (model(X).flatten() - Y).square().mean()
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        pred = model(X).flatten()
        delta = float((Y - pred).mean())
        v.check(abs(float((Y - pred - delta).mean())) < 1e-12, "center")
    cfg = dict(
        seed=SEED,
        steps=28,
        train=train,
        test=test,
        n=len(y),
        changes=int(flip.sum()),
        delta=delta,
        avg=float(y.mean()),
        params=sum(a.numel() for a in model.parameters()),
    )
    path = out / (f + ".pt")
    torch.save(
        dict(
            cfg=cfg,
            model_state_dict=model.state_dict(),
            prob=torch.from_numpy(p),
            utility=torch.from_numpy(u),
        ),
        path,
    )
    cp = torch.load(path, map_location="cpu", weights_only=True)
    cpu = net().eval()
    cpu.load_state_dict(cp["model_state_dict"])
    v.check(
        cp["cfg"] == cfg
        and np.array_equal(cp["prob"].numpy(), p)
        and np.array_equal(cp["utility"].numpy(), u),
        "reload",
    )

    def evaluate(x):
        with torch.inference_mode():
            X = torch.from_numpy(x)
            mu = model(X.cuda()).flatten().cpu().numpy()
            obs = cpu(X).flatten().numpy()
        s = scores(x, p, u, mu, delta, cfg["avg"])
        reload = scores(x, p, u, obs, delta, cfg["avg"])
        error = float(np.abs(mu - obs).max())
        v.check(
            error < 1e-10 and all(np.array_equal(s[k] > 0, reload[k] > 0) for k in s),
            "parity",
        )
        return s, error

    return dict(**cfg, checkpoint=v.digest(path)), evaluate


def run(root, out):
    import torch

    v.check(v.digest(root / "gain/plan.txt") == PLAN, "plan")
    out.mkdir(exist_ok=False)
    torch.use_deterministic_algorithms(True)
    dev = dict(
        scope="development_only",
        eligible_for_confirmation=False,
        eligible_for_release=False,
    )
    train = read(root, TRAIN)
    fits = {f: fit(train, f, out) for f in sorted(set(map(family, train)))}
    report = dict(
        **dev,
        post_hoc=True,
        plan=PLAN,
        source=v.digest(Path(__file__)),
        extractor=v.digest(Path(v.__file__)),
        inputs=PINS,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        folds={k: cfg for k, (cfg, _) in fits.items()},
        runs={},
    )
    for name in list(PINS)[1:]:
        model = name.split("/")[1].rsplit("-", 1)[0]
        lanes = {}
        vectors = {}
        for k, d in read(root, name).items():
            cfg, evaluate = fits[family(k)]
            v.check(k not in cfg["train"] and k in cfg["test"], "leak")
            s, err = evaluate(d["x"])
            vectors.update({k + "_" + a: z for a, z in dict(**s, gain=d["y"]).items()})
            lanes[k] = dict(
                arrivals=d["arrivals"],
                eligible=len(d["y"]),
                gain=int(d["y"].sum()),
                max_abs=err,
                results=stats(d, s),
            )
        path = out / (model + ".npz")
        np.savez(path, **vectors)
        report["runs"][model] = dict(
            lanes=lanes, totals=summarize(lanes), vectors=v.digest(path)
        )
    report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (out / "GAIN.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("done", report["device"], report["peak_reserved_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
