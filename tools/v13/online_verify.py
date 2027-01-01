"""Minimax independent of the Rust oracle. Check prior geometric orbits with side to move."""

import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import jan_eight_verify as v
from .dev_replay import OUT, DEV, require, digest
from . import paid_retest as before

ROOT = OUT / "online01"
PANEL = ROOT / "new/data/panel.jsonl"
PIN = "5d2c42ef00aefe33d305c252944a196038ed3af6585f88c8102ebcaf33acf2a3"


def canonical(state):
    lane, board, p = state
    n = 7 if lane == "gravity_connect4" else 5 if lane == "hex5" else int(lane[-1])
    grid = [board[i : i + n] for i in range(0, len(board), n)]

    def flip(z):
        return [r[::-1] for r in z]

    if lane == "gravity_connect4":
        variants = [grid, flip(grid)]
    elif lane == "hex5":
        variants = [grid, flip(grid)[::-1]]
    else:
        variants = []
        for _ in range(4):
            variants.extend([grid, flip(grid)])
            grid = list(zip(*grid[::-1]))
    return (lane, min(tuple(c for r in xx for c in r) for xx in variants), p)


def main():
    origin = json.loads(PANEL.with_name("origin.json").read_text())
    prior = OUT / "paid01/panel/new/panel.jsonl"
    paths = [PANEL, before.PANEL, prior, v.RAW / "panel.jsonl"]
    pins = [
        PIN,
        before.PIN,
        "475c97d0525cc99cc2d183e9df413e1474ee5135e0d78a4ad490aefdb640cfab",
        v.EXPECTED,
    ]
    require(
        pins == list(map(digest, paths))
        and origin["panel"] == PIN
        and origin["builder"] == digest(Path(__file__).with_name("online_panel.py")),
        "binding",
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        sets = [
            list(
                pool.map(
                    v.solve, map(json.loads, p.read_text().splitlines()), chunksize=6
                )
            )
            for p in paths
        ]
    groups = []
    for batch in sets:
        groups.append({canonical(state) for n, state in batch})
    lanes = {}
    for lane in v.LANES:
        current = {s for s in groups[0] if s[0] == lane}
        require(len(current) == 256, "orbit")
        lanes[lane] = dict(
            n=len(current),
            actions=sum(n for n, s in sets[0] if s[0] == lane),
            shared=[len(current & old) for old in groups[1:]],
        )
    return dict(
        **DEV,
        origin=origin,
        verifier=digest(Path(__file__)),
        priors=pins[1:],
        lanes=lanes,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
