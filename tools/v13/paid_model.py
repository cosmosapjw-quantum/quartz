"""Fit the paid marginal effect, separating offline targets and deployable feedback."""

import json
from pathlib import Path
import numpy as np
from .paid_pairs import p, g, fitdata, digest, DEV, require

OUT = p.ROOT / "model"
FOLDS = sorted(set(map(g.family, p.LANES)))


def fit(out):
    import torch

    torch.set_num_threads(1)
    data = {k: fitdata(k) for k in p.LANES}
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        device=torch.cuda.get_device_name(),
        protocol=digest(OUT / "protocol.md"),
        folds={},
    )
    for f in FOLDS:
        info, fn = g.fit(data, f, out)

        def joined(key):
            return np.concatenate([data[k][key] for k in info["train"]])

        x = joined("x")
        # Predict visible prefix-to-paid change, never counterfactual change, for feedback.
        obs = (x[joined("feedback")].sum(0) + 0.5) / (x.sum(0) + 1)
        s, error = fn(x)
        files = out / (f + ".npz")
        np.savez(files, feedback=obs, kt=s["kt"], neural=s["centered"])
        report["folds"][f] = dict(
            **info,
            nonzero=int(np.count_nonzero(joined("y"))),
            feedback_yes=int(joined("feedback").sum()),
            bank=digest(files),
            reload_max=error,
        )
        print(
            f,
            info["n"],
            info["changes"],
            report["folds"][f]["nonzero"],
            error,
            flush=True,
        )
    report["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (out / "model.json").write_text(json.dumps(report, indent=2) + "\n")


def load(lane, out=OUT):
    import torch

    f = g.family(lane)
    info = json.loads((out / "model.json").read_text())["folds"][f]
    cp, data = out / (f + ".pt"), out / (f + ".npz")
    require(
        digest(cp) == info["checkpoint"]
        and digest(data) == info["bank"]
        and (info["train"], info["test"]) == g.split(f),
        "bank or fold",
    )
    z = torch.load(cp, map_location="cpu", weights_only=True)
    obj = {k: v.numpy() for k, v in z["model_state_dict"].items()}
    with np.load(data) as a:
        return dict(
            **obj,
            prob=z["prob"].numpy(),
            utility=z["utility"].numpy(),
            delta=z["cfg"]["delta"],
            **{k: a[k] for k in a.files},
        )


if __name__ == "__main__":
    fit(OUT)
