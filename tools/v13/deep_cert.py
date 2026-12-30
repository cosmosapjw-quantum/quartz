"""Check candidate persistent wins at every legal child in the D4 panel."""

import json
import subprocess
from pathlib import Path
import sys
from .dev_cert_native import transform, ROOT, d


def panel():
    cases = json.loads(
        (ROOT / "docs/research/quartz-clipr-20261230/cert.json").read_text()
    )["cases"]
    fixed = [
        ([109, 110, 0, 111, 2, 112, 4, 113], [114]),
        ([], list(range(225))),
        ([0, 110, 2, 111, 4, 112, 6, 113], []),
        ([0, 110, 1, 111, 2, 112, 3, 113], [4]),
    ]
    trials = [("O", z["history"], z["safe"]) for z in cases] + [
        ("F", a, b) for a, b in fixed
    ]
    for rule, h, s in trials:
        for k in range(8):
            yield rule, [transform(a, k) for a in h], sorted(transform(a, k) for a in s)


def native(src, out):
    out.mkdir()
    rules = src / "src/games/gomoku15.rs"
    game = src / "src/game.rs"
    probe = ROOT / "tools/v13/deep_cert.rs"
    p, sep, _ = rules.read_bytes().partition(b"use crate::mcts::gvoc::GvocConfig;")
    d.require(sep, "boundary")
    (out / "gomoku15.rs").write_bytes(p)
    (out / "game.rs").write_bytes(game.read_bytes())
    (out / "deep_cert.rs").write_bytes(probe.read_bytes())
    libs = d.OUT / "build/release/build"
    (rand,) = libs.glob("rand/*/out/librand-*.rlib")
    paths = ["-Ldependency=" + str(x) for x in sorted(libs.glob("*/*/out"))]
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "deep_cert.rs",
            "--extern",
            "rand=" + str(rand),
            *paths,
        ],
        check=True,
        cwd=out,
    )
    samples = list(panel())
    feed = (
        "\n".join(rule + " " + " ".join(map(str, h)) for rule, h, s in samples) + "\n"
    )
    raw = subprocess.check_output([str(out / "deep_cert")], input=feed, text=True)
    (out / "input.txt").write_text(feed)
    (out / "rows.txt").write_text(raw)
    pairs = []
    elapsed = []
    for (_, _, s), line in zip(samples, raw.splitlines(), strict=True):
        count, ns, actual = line.split(maxsplit=2)
        d.require(json.loads(actual) == s, "unsafe")
        pairs.append(int(count))
        elapsed.append(int(ns))
    d.require(len(pairs) == 152 and sum(pairs) == 4170696, "coverage")
    report = dict(
        **d.DEV,
        states=len(pairs),
        pairs=sum(pairs),
        max_ns=max(elapsed),
        rules=d.digest(rules),
        game=d.digest(game),
        probe=d.digest(probe),
        rows=d.digest(out / "rows.txt"),
    )
    (out / "summary.json").write_text(d.encode(report) + "\n")
    print(report)


if __name__ == "__main__":
    native(*map(Path, sys.argv[1:]))
