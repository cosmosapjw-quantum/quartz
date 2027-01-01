"""Train signed 48 to 160 intervention observers without the next panel or test evaluator."""

from pathlib import Path
import json
import sys
import numpy as np
from . import paid_product as b, jan_gain as g
from .paid_product import c, require, digest, DEV

ANCHOR = "fdf96243c1dea214f8aff1ada53ee6757434ddd563d2b3701a74265e8e77dfc8"
MODES = ("kt", "mlp", "mixture")


def head(weights, x, u):
    x = x.reshape(-1, 28, 4)
    require(
        np.all((x == 0) | (x == 1))
        and np.all(x.sum(2) == 1)
        and len(u) == len(x)
        and np.isfinite(weights).all(),
        "relation cells",
    )
    k = x.argmax(2) + np.arange(28) * 4
    z, a, h = weights[:, k]
    w = np.exp(z - z.max(axis=1, keepdims=True))
    return (2 * np.tanh(a + u[:, None] * h) * w).sum(1) / w.sum(1)


def fit_head(x, u, y):
    import torch

    weights = torch.zeros(
        3, 112, device="cuda", dtype=torch.float64, requires_grad=True
    )
    opt = torch.optim.Adam([weights])
    keys = torch.from_numpy(x.reshape(-1, 28, 4).argmax(2) + np.arange(28) * 4).cuda()
    q = torch.from_numpy(u).cuda()
    yy = torch.from_numpy(y).cuda()

    def compute():
        z, a, h = weights[:, keys]
        return (torch.softmax(z, dim=1) * 2 * torch.tanh(a + q[:, None] * h)).sum(1)

    for _ in range(28):
        opt.zero_grad()
        loss = (compute() - yy).square().mean()
        loss.backward()
        opt.step()
    w = weights.detach().cpu().numpy()
    error = float(np.max(np.abs(compute().detach().cpu().numpy() - head(w, x, u))))
    require(error < 1e-11, "CUDA parity")
    return w, error


def data(rows):
    return dict(
        x=np.stack([g.features(a["obs"], a["obs"]["short"]) for a in rows]),
        flip=np.array([a["action"] != a["obs"]["short"]["chosen_idx"] for a in rows]),
        y=np.array([a["s"] - a["t"] for a in rows], float),
        u=np.array([c.uncertainty(a["obs"]["short"]) for a in rows]),
    )


def fit(root):
    import torch

    torch.set_num_threads(1)
    src = c.ROOT / "replica"
    require(
        digest(src / "endpoints.json") == ANCHOR and digest(b.r.PANEL) == b.r.PIN,
        "source",
    )
    meta = json.loads((src / "endpoints.json").read_text())
    rows = b.load(
        src, "Gen2-174", meta, list(map(json.loads, b.r.PANEL.read_text().splitlines()))
    )
    obs = {
        k: data(
            [
                x
                for x in rows
                if x["lane"] == k and x["obs"]["short"]["sims_total"] == 48
            ]
        )
        for k in c.LANES
    }
    out = dict(
        **DEV,
        source=digest(Path(__file__)),
        protocol=digest(root / "protocol.txt"),
        input=ANCHOR,
        device=torch.cuda.get_device_name(),
        folds={},
    )
    for f in sorted({g.family(k) for k in c.LANES}):
        stats, fn = g.fit(obs, f, root)
        x, u, y, flip = [
            np.concatenate([obs[k][name] for k in stats["train"]])
            for name in ("x", "u", "y", "flip")
        ]
        w, err = fit_head(x[flip], u[flip], y[flip])
        old, reload_error = fn(x)
        mix = head(w, x, u) * (x @ g.kt(x, flip, y)[0] / 28)
        cuts = {
            name: float(np.mean(z))
            for name, z in zip(MODES, [old["kt"], old["centered"], mix], strict=True)
        }
        path = root / (f + ".npz")
        ck = torch.load(root / (f + ".pt"), map_location="cpu", weights_only=True)
        np.savez(
            path,
            mixture=w,
            prob=ck["prob"].numpy(),
            utility=ck["utility"].numpy(),
            **{k: t.numpy() for k, t in ck["model_state_dict"].items()},
        )
        out["folds"][f] = dict(
            **stats,
            parameters=336,
            positive=int((y > 0).sum()),
            negative=int((y < 0).sum()),
            cuts=cuts,
            weights=digest(path),
            error=max(err, reload_error),
        )
        print(f, len(x), cuts, flush=True)
    out["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (root / "fit.json").write_text(json.dumps(out, indent=2) + "\n")


def predict(root, fold, rows):
    info = json.loads((root / "fit.json").read_text())["folds"][fold]
    path = root / (fold + ".npz")
    require(
        digest(path) == info["weights"]
        and (info["train"], info["test"]) == g.split(fold),
        "fold",
    )
    x = np.stack([g.features(a, a["short"]) for a in rows])
    u = np.array([c.uncertainty(a["short"]) for a in rows])
    with np.load(path) as w:
        prob = x @ w["prob"] / 28
        kt = x @ w["utility"] / 28
        neural = (
            np.tanh(x @ w["0.weight"].T + w["0.bias"]) @ w["2.weight"].T + w["2.bias"]
        ).flatten()
        return dict(
            kt=kt,
            mlp=prob * (neural + info["delta"]),
            mixture=prob * head(w["mixture"], x, u),
        ), info["cuts"]


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
