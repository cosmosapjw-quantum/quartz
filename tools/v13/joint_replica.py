"""Unchanged GQ4 and GQ intervention on the remaining 34 dev openings."""

import json
from pathlib import Path
from unittest.mock import patch
from . import joint_veto as v
from .dev_replay import require, digest, OUT

ROOT = OUT / "joint01/replica"
PROTOCOL = "4dd2cabc9494a37db537ec3f819695254cb8e849a327da6f476dc2f82d684f40"
N = 34
ORIGINAL = v.game
VETO = v.ROOT


def schedule():
    return [
        (i, x, "A1", b)
        for i in range(N)
        for x in (("GQ4", "GQ") if i % 2 == 0 else ("GQ", "GQ4"))
        for b in (i % 2 == 0, i % 2 == 1)
    ]


def openings():
    from scripts.p2 import p2bench as p

    rows = sorted(
        [z for z in p.opening_bank() if z["split"] == "dev"], key=lambda z: z["sha"]
    )
    old = json.loads((VETO / "measured/id.json").read_text())
    require(
        len(rows) == 106
        and old["openings"] == rows[48:72]
        and old["source"] == digest(Path(v.__file__))
        and old["backend"] == digest(Path(v.j.__file__)),
        "original",
    )
    return rows[72:]


def reseed(sides, sess, model, proc, opening, key):
    out = ORIGINAL(sides, sess, model, proc, opening, (key[0] + 24, *key[1:]))
    out["key"] = key
    return out


def run():
    with patch.multiple(
        v,
        ROOT=ROOT,
        PROTOCOL=PROTOCOL,
        openings=openings,
        schedule=schedule,
        game=reseed,
    ):
        v.run()
    (ROOT / "runner.sha").write_text(digest(Path(__file__)) + "\n")


if __name__ == "__main__":
    run()
