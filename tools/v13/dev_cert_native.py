"""Confirm every two-ply result by applying the native moves, including transformed inputs."""

import json
from pathlib import Path
import subprocess
import tempfile

from . import dev_replay as d
from .dev_cert import RULE_SHA

ROOT = Path(__file__).resolve().parents[2]
TRAIT = "ca3a62690247e0310cbb9edeafbf59db41b5bef06fec0153b3b558100b46143a"


def transform(a, g):
    x, y = divmod(a, 15)
    if g & 4:
        y = 14 - y
    for _ in range(g % 4):
        x, y = y, 14 - x
    return 15 * x + y


def compile_probe(out):
    rules = ROOT / "src/games/gomoku15.rs"
    game = ROOT / "src/game.rs"
    probe = ROOT / "tools/v13/cert_omok.rs"
    d.require(d.digest(rules) == RULE_SHA and d.digest(game) == TRAIT, "rules drift")
    # Exclude only the MCTS presets and their test module.
    prefix, marker, _ = rules.read_bytes().partition(
        b"use crate::mcts::gvoc::GvocConfig;"
    )
    d.require(marker, "missing module boundary")
    (out / "gomoku15.rs").write_bytes(prefix)
    (out / "game.rs").write_bytes(game.read_bytes())
    (out / "cert_omok.rs").write_bytes(probe.read_bytes())
    libs = d.OUT / "build/release/build"
    (rand,) = libs.glob("rand/*/out/librand-*.rlib")
    paths = ["-Ldependency=" + str(x) for x in sorted(libs.glob("*/*/out"))]
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "cert_omok.rs",
            "--extern",
            "rand=" + str(rand),
            *paths,
        ],
        cwd=out,
        check=True,
    )
    return dict(
        rule_sha256=RULE_SHA,
        game_sha256=TRAIT,
        probe=d.digest(probe),
        rand=d.digest(rand),
        rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
    )


def main():
    src = ROOT / "docs/research/quartz-clipr-20261230/cert.json"
    out = Path(tempfile.mkdtemp(dir=d.OUT / "fusion/cert"))
    print(out, flush=True)
    ids = compile_probe(out)
    rows = json.loads(src.read_text())["cases"]
    d.require(len(rows) == 15, "missing conflicts")
    fixed = dict(
        history=[109, 110, 0, 111, 2, 112, 4, 113],
        safe=[114],
        legal=range(217),
        replies_checked=46872,
        winning_replies=216,
    )
    extra = [
        dict(history=[], safe=list(range(225))),
        dict(history=[0, 110, 2, 111, 4, 112, 6, 113], safe=[]),
        dict(history=[0, 110, 1, 111, 2, 112, 3, 113], safe=[4]),
    ]
    specs = [("O", r) for r in rows] + [("F", fixed)] + [("F", r) for r in extra]
    requests, expected = [], []
    for rule, r in specs:
        for g in range(8):
            requests.append(
                " ".join([rule, *[str(transform(a, g)) for a in r["history"]]])
            )
            expected.append((r, g))
    outputs = subprocess.check_output(
        [str(out / "cert_omok")], input="\n".join(requests) + "\n", text=True
    )
    (out / "native.txt").write_text(outputs)
    records = []
    for (r, g), line in zip(expected, outputs.splitlines(), strict=True):
        count, checked, loss, ns, good = line.split(maxsplit=4)
        d.require(
            json.loads(good) == sorted(transform(a, g) for a in r["safe"]),
            "safe action mismatch",
        )
        if "legal" in r:
            d.require(
                (int(count), int(checked), int(loss))
                == (len(r["legal"]), r["replies_checked"], r["winning_replies"]),
                "branch mismatch",
            )
        records.append(
            dict(
                actions=int(count),
                pairs=int(checked),
                losing_pairs=int(loss),
                kernel_ns=int(ns),
            )
        )
    report = dict(
        **d.DEV,
        **ids,
        input=d.digest(src),
        native_lines=d.digest(out / "native.txt"),
        groups={"omok": 120, "freestyle": 8, "controls": 24},
        records=records,
    )
    (out / "native.json").write_text(d.encode(report) + "\n")
    print(
        len(records),
        sum(r["pairs"] for r in records),
        max(r["kernel_ns"] for r in records),
    )


if __name__ == "__main__":
    main()
