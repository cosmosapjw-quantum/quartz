"""Contrast and switch checks plus an audit of the original logged root population."""

from pathlib import Path
import gzip
import json
import hashlib
import numpy as np


def checks():
    rng = np.random.default_rng(168)
    err = 0
    for k in [1, 2, 4, 16]:
        for _ in range(40):
            c = rng.normal(size=(k, 64))
            v = rng.normal(size=64)
            v /= np.linalg.norm(v)
            x = c - c.mean(0)
            y = x - 2 * np.outer(x @ v, v) + v
            y -= y.mean(0)
            err = max(err, float(abs(x @ x.T - y @ y.T).max()))
    assert err < 1e-10
    bounds = 0
    for _ in range(1000):
        lo, hi = sorted(rng.uniform(0, 1, 2))
        a, b = sorted(rng.uniform(-2, 2, 2))
        for p in [lo, hi]:
            for m in [a, b]:
                assert min(lo * a, hi * a) <= p * m <= max(lo * b, hi * b)
                bounds += 1
    return dict(gram_max=err, corners=bounds)


def audit(directory):
    summary = {}
    for f in sorted(directory.glob("*_cf.jsonl.gz")):
        data = [s for row in gzip.open(f, "rt") for s in json.loads(row)["steps"]]
        y = np.array([s["realized_gain"] for s in data])
        switch = np.array([s["a0"] != s["a_q"] for s in data])
        assert all(s["flipped"] == flag for s, flag in zip(data, switch))
        assert np.all(y[~switch] == 0) and abs(y).max() <= 2
        summary[f.stem] = dict(
            n=len(y),
            switches=int(switch.sum()),
            gain=float(y.mean()),
            harmful=int((y < 0).sum()),
            helpful=int((y > 0).sum()),
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        )
    assert len(summary) == 9
    return summary


if __name__ == "__main__":
    import sys

    print(json.dumps(dict(numeric=checks(), logged=audit(Path(sys.argv[1]))), indent=2))
