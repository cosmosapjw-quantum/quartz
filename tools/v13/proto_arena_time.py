"""Hold the played positions, requested tables and probe order fixed for timing."""

from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from . import proto_arena as game, joint_veto as old
from .dev_replay import DEV, digest, require


def requests(ops, games):
    for g in games:
        moves = ops[g["key"][0]]["moves"].copy()
        for r in g["moves"]:
            if r["cert"]:
                yield r["arm"] + "-root", moves.copy(), r["cert"]["bounds"]
                for p in r.get("probes", []):
                    yield "GQ4-post", moves + [p["a"]], p["table"]
            moves.append(r["best"])


def query(proc, moves, table):
    start = time.monotonic_ns()
    print("gomoku7", *moves, file=proc.stdin, flush=True)
    turn, nodes, ns, b = json.loads(proc.stdout.readline())
    wall = time.monotonic_ns() - start
    require(
        turn == (-1 if len(moves) % 2 else 1)
        and nodes > 0
        and 0 < ns <= wall
        and b == table,
        "proof",
    )
    return dict(ns=ns, wall_ns=wall, nodes=nodes)


def aggregate(rows):
    result = {}
    for kind in ("GQ-root", "GQ4-root", "GQ4-post", "GQ4", "all"):
        sub = [r for r in rows if kind == "all" or r["type"].startswith(kind)]
        stats = {}
        for tag in ("old", "new"):
            t = Counter()
            for row in sub:
                t.update(row[tag])
            stats[tag] = dict(
                t,
                median_wall_ns=float(np.median([v[tag]["wall_ns"] for v in sub])),
                p95_wall_ns=float(np.quantile([v[tag]["wall_ns"] for v in sub], 0.95)),
            )
        result[kind] = dict(
            n=len(sub),
            bounds=sum(v["actions"] for v in sub),
            **stats,
            wall_speedup=stats["old"]["wall_ns"] / stats["new"]["wall_ns"],
            internal_speedup=stats["old"]["ns"] / stats["new"]["ns"],
        )
    return result


def run():
    path = game.ROOT / "measured/games.jsonl"
    target = game.ROOT / "proof.jsonl"
    games = list(map(json.loads, path.read_text().splitlines()))
    require([tuple(z["key"]) for z in games] == game.schedule(), "order")
    frozen = json.loads((game.ROOT / "frozen.json").read_text())
    require(
        digest(old.PROOF) == old.GATE
        and digest(game.PROOF) == frozen["gate"]
        and digest(game.ROOT / "plan.json") == frozen["plan"],
        "identity",
    )
    seq = list(requests(game.openings(), games))
    with ExitStack() as stack:
        processes = {
            tag: stack.enter_context(
                subprocess.Popen(
                    [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
                )
            )
            for tag, exe in (("old", old.PROOF), ("new", game.PROOF))
        }
        out = stack.enter_context(target.open("x"))
        try:
            for proc in processes.values():
                query(proc, *seq[0][1:])
            for i, (kind, moves, table) in enumerate(seq):
                row = dict(i=i, type=kind, actions=len(table))
                for tag in ("old", "new") if i % 2 == 0 else ("new", "old"):
                    row[tag] = query(processes[tag], moves, table)
                print(json.dumps(row), file=out)
        finally:
            for proc in processes.values():
                proc.stdin.close()
            for proc in processes.values():
                require(proc.wait(timeout=15) == 0, "process")
    return verify()


def verify():
    path = game.ROOT / "measured/games.jsonl"
    target = game.ROOT / "proof.jsonl"
    games = list(map(json.loads, path.read_text().splitlines()))
    records = list(map(json.loads, target.read_text().splitlines()))
    for i, (row, (kind, moves, table)) in enumerate(
        zip(records, requests(game.openings(), games), strict=True)
    ):
        require(
            row["i"] == i and row["type"] == kind and row["actions"] == len(table),
            "replay",
        )
        for tag in ("old", "new"):
            s = row[tag]
            require(0 < s["ns"] <= s["wall_ns"] and s["nodes"] > 0, "times")
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        games=digest(path),
        old_gate=digest(old.PROOF),
        new_gate=digest(game.PROOF),
        raw=digest(target),
        results=aggregate(records),
    )


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            verify() if sys.argv[1:] == ["verify"] else run(), indent=2, allow_nan=False
        )
    )
