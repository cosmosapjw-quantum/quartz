"""Replay both CPU clocks against the final timing change on the same fixtures."""

import json
import os
from pathlib import Path
from contextlib import closing
from . import jan_latency as j
from .dev_replay import DEV, PersistentServerV13, digest, require, encode, OUT


def main():
    root = OUT / "jan01/charge"
    before = Path(os.environ["BIN"])
    after = Path(os.environ["JB"]) / "charge/target/release/mcts_demo"
    env = {"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1"}
    sources = [digest(p) for p in (before, after)]
    assert sources[1] == (root / "bin.sha256").read_text().split()[0]
    result = dict(**DEV, source=digest(Path(__file__)), binaries=sources, env=env)
    fixtures = j.fixtures()
    raw = root / "cpu.jsonl"
    with (
        raw.open("x") as f,
        closing(PersistentServerV13(before, env=env)) as base,
        closing(PersistentServerV13(after, env=env)) as candidate,
    ):
        for clock in ("virtual", "wall"):
            rows = []
            for rep in range(4):
                for i, x in enumerate(fixtures):
                    req = j.request(x, clock)
                    pair = [None, None]
                    for side in (0, 1) if (i + rep) % 2 == 0 else (1, 0):
                        pair[side] = j.observe(req, (base, candidate)[side])
                    row = dict(pair=pair, rep=rep, i=i, req=req, clock=clock)
                    f.write(encode(row) + "\n")
                    rows.append(row)
                    j.compare(pair, clock)
            require(len(rows) == 552, "coverage")
            result[clock] = j.summarize(rows, clock)
            print(clock, result[clock], flush=True)
    result["raw"] = digest(raw)
    (root / "cpu.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
