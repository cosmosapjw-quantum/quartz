"""Run the local A6 M checkpoint through a real UCI child process."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .a6_uci import _check, position


def main():
    root = Path(os.environ["V6"])
    asset = root / "mix/M.pt"
    sha = json.loads((root / "mix/FIT.json").read_text())["arms"]["M"]["sha"]
    _check(hashlib.sha256(asset.read_bytes()).hexdigest() == sha, "M changed")
    env = dict(os.environ, QUARTZ_A6_WEIGHTS=str(asset), QUARTZ_A6_SHA256=sha)
    env.pop("QUARTZ_UCI_ON_FD3", None)
    openings = [
        "startpos",
        "startpos moves e2e4",
        "startpos moves e2e4 e7e5 g1f3 b8c6 f1e2 g8f6 e1g1",
        "startpos moves f2f3 e7e5 g2g4",
    ]
    clocks = ["virtual", "wall", "virtual", "virtual"]
    cmds = ["uci", "ucinewgame", "isready"]
    for op, clock in zip(openings, clocks, strict=True):
        cmds.extend(["position " + op, "go" if clock == "virtual" else "go movetime 8"])
    cmds.extend(
        [
            "position startpos moves f2f3 e7e5 g2g4 d8h4",
            "go",
            "position fen invalid",
            "go",
            "position startpos",
            "go depth 16",
            "quit",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-u", "-m", "tools.v13.a6_uci"],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        input="\n".join(cmds) + "\n",
        timeout=120,
    )
    print(proc.stdout, flush=True)
    _check(proc.returncode == 0, "engine process")
    lines = proc.stdout.splitlines()
    _check(
        "uciok" in lines
        and "readyok" in lines
        and any(s.startswith("info string model " + sha + " ") for s in lines),
        "handshake",
    )
    moves = [s.split()[1] for s in lines if s.startswith("bestmove ")]
    info = [s for s in lines if s.startswith("info string clock ")]
    _check(
        len(moves) == 7 and moves[-3:] == ["0000"] * 3 and moves[3] == "d8h4",
        "mate or error response",
    )
    _check(len(info) == 4 and [s.split()[3] for s in info] == clocks, "search clocks")
    for op, move in zip(openings, moves[:4], strict=True):
        _check(
            move in {m.uci() for m in position(op.split()).legal_moves}, "illegal move"
        )
    result = dict(
        model=sha,
        commands=cmds,
        transcript=lines,
        source=hashlib.sha256(
            Path(__file__).with_name("a6_uci.py").read_bytes()
        ).hexdigest(),
        child_exit=proc.returncode,
        verified_legal=4,
        negative_or_terminal=3,
    )
    target = root / "uci/SMOKE.json"
    with target.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("verified UCI", sha)


if __name__ == "__main__":
    main()
