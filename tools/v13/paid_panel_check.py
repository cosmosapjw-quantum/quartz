"""Independent eight-empty verification of every legal action before scoring."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import jan_eight_verify as v
from .dev_replay import require, DEV, digest, OUT

ROOT = OUT / "paid01/panel/new"


def main():
    meta = json.loads((ROOT / "origin.json").read_text())
    require(
        meta["oracle"] == digest(Path(__file__).with_name("paid_panel.rs"))
        and meta["panel"] == digest(ROOT / "panel.jsonl"),
        "origin",
    )
    require(v.EXPECTED == digest(v.RAW / "panel.jsonl"), "prior")
    x, y = (
        [json.loads(t) for t in (p / "panel.jsonl").read_text().splitlines()]
        for p in (ROOT, v.RAW)
    )
    summary = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k in v.LANES:
            new, old = ([r for r in rows if r["lane"] == k] for rows in (x, y))
            checks = list(pool.map(v.solve, new, chunksize=4))
            require(len({a for _, a in checks}) == len(new) == 256, "panel")
            seen = {tuple(r["moves"]) for r in old}
            summary[k] = dict(
                n=len(new),
                actions=sum(n for n, _ in checks),
                differing=sum(len(set(r["values"])) > 1 for r in new),
                repeated_history=sum(tuple(r["moves"]) in seen for r in new),
            )
            print(k, summary[k], flush=True)
    result = dict(
        **DEV,
        source=digest(Path(__file__)),
        origin=meta,
        lanes=summary,
        prior=v.EXPECTED,
    )
    (ROOT.parent / "panel.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
