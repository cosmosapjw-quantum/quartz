"""Transfer frozen CPU readouts between GPU evaluators, without refitting."""

import json
from pathlib import Path
import torch
from torch.nn.functional import linear
import numpy as np
from . import deep_relations as r
from .deep_capture import OUT, BASE
from .deep_transfer import digest, require, DEV


def check():
    torch.set_num_threads(1)
    primary = OUT / "relations.json"
    data = json.loads(primary.read_text())
    a, _ = r.t.load("p1a", r.t.A, "Gen2-174")
    b, m = r.t.load("p1b", r.sw.B, "Combo171")
    db = BASE / "p1c/tmpwuwgz5au"
    report = {}
    for family, info in data["folds"].items():
        tr, te = r.games(family)
        require(tr == info["train"] and te == info["test"], "different fold")
        training = [
            item for lane in tr for item in a[lane] if r.t.eligible(item["short"])
        ]
        bank = r.sw.fit(training)
        prior = np.stack([bank.forecast(z) for z in r.GRID])
        counts = np.stack([bank.changed[r.v.pair(z)] for z in r.GRID])
        c = counts / counts.sum(-1, keepdims=True)
        path = db / (family + ".pt")
        require(digest(path) == info["weight"], "mismatched weights")
        w = torch.load(path, weights_only=True)
        z = 2 * torch.tensor(r.GRID, dtype=torch.float32)[:, torch.tensor(r.PAIRS)] - 1
        x = torch.cat([z, z.prod(-1, keepdim=True)], -1)
        h = linear(x, w["body.0.weight"], w["body.0.bias"]).tanh()
        logits = linear(h, w["body.2.weight"], w["body.2.bias"]) + w["bias"]
        p = logits[..., 0].double().sigmoid().numpy()
        cn = logits[..., 1:].double().softmax(-1).numpy()
        for k in te:
            for da in (a, b):
                rows = [v for v in da[k] if r.t.eligible(v["short"])]
                results = r.evaluate(rows, prior, c, p, cn)
                if da is a:
                    for key, v in results["results"].items():
                        ref = data["lanes"][k]["results"][key]
                        require(
                            all(
                                v[j] == ref[j]
                                for j in ("chosen", "regret", "gain_mse", "brier")
                            ),
                            "A replay",
                        )
                else:
                    report[k] = results
    summary = {
        method: sum(f["results"][method]["regret"] for f in report.values())
        for method in report["hex5"]["results"]
    }
    print(summary)
    for k, v in report.items():
        print(k, [w["regret"] for w in v["results"].values()])
    (BASE / "transfer2/alternate.json").write_text(
        json.dumps(
            dict(
                **DEV,
                post_hoc=True,
                source=digest(Path(__file__)),
                primary=digest(primary),
                raw=m["raw"],
                lanes=report,
                regret=summary,
            ),
            indent=2,
            allow_nan=False,
        )
        + chr(10)
    )


if __name__ == "__main__":
    check()
