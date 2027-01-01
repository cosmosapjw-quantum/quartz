"""Reconstruct aggregates from unrounded paired timing rows."""

import gzip
import json
import os
from pathlib import Path
from collections import defaultdict
from .dev_replay import digest, require
from .alpha_bench import LANES
from .alpha_runtime import FAMILY


def stats(series):
    x = sorted(series)
    n = len(x)
    require(n > 0 and all(type(t) is int and t > 0 for t in x), "clock")
    return dict(
        n=n,
        sum=sum(x),
        median=(x[(n - 1) // 2] + x[n // 2]) / 2,
        p99=x[(99 * n - 1) // 100],
        late8=sum(v > 8000000 for v in x),
    )


def rows(path, name, raw):
    o = json.loads((path / name).read_text())
    require(digest(path / raw) == o["raw"], "wire")
    with gzip.open(path / raw, "rt") as f:
        return o, list(map(json.loads, f))


def bench(path):
    data, ts = rows(path, "BENCH.json", "paired.jsonl.gz")
    traces = {}
    clocks = defaultdict(list)
    for tag, p, i, x, y, verdict in ts:
        n = 1188 if tag == "replay" else 64
        require(
            tag in ("replay", *LANES)
            and p in (0, 1)
            and i == len(clocks[tag, p, 0]) < n,
            "index",
        )
        if p == 0:
            traces[tag, i] = verdict
        else:
            require(traces[tag, n - i - 1] == verdict, "reverse decision")
        for k, v in enumerate((x, y)):
            clocks[tag, p, k].append(v)
    require(len(ts) == 3016 and len(traces) == 1508, "coverage")
    for tag in ("replay", *LANES):
        a = data["replay"] if tag == "replay" else data["search"][tag]
        for p, t in enumerate(a["passes"]):
            require(
                t["ipc"] == stats(clocks[tag, p, 0])
                and t["native"] == stats(clocks[tag, p, 1]),
                "totals",
            )
    return data


def gpu(path):
    data, ts = rows(path, "GPU.json", "timing.jsonl.gz")
    clocks = defaultdict(list)
    for game, m, n, p, i, x, y, d, e in ts:
        key = (game, m, n)
        require(
            game in FAMILY
            and m in ("OO", "CC", "PR")
            and n in (1, 12, 48)
            and p in (0, 1)
            and 0 <= i < 12
            and p * 12 + i == len(clocks[key, 0])
            and d == 0
            and e is True,
            "graph",
        )
        for k, v in enumerate((x, y)):
            clocks[key, k].append(v)
    require(len(ts) == 1944 and len(data["cells"]) == 81, "coverage")
    for a in data["cells"]:
        key = (a["game"], a["model"], a["n"])
        for k, t in enumerate(("full", "fast")):
            require(a[t] == stats(clocks.pop((key, k))), "cell")
    require(
        not clocks
        and [sum(x[i] for x in ts) for i in (5, 6)] == [data["full"], data["fast"]],
        "rollup",
    )
    return data


if __name__ == "__main__":
    base = Path(os.environ["V2"])
    for obj in (bench(base / "bench"), gpu(base / "reader")):
        print(obj["engine"], obj["raw"])
