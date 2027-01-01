"""Compare A6 pilot trajectories against a rebuilt server and adjudicate adversarial inputs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import subprocess

from .a6_rules import digest, engine, index, replay, require, ROOT
from .dev_replay import fingerprint


@contextmanager
def session(path):
    with subprocess.Popen(
        [str(path), "--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=dict(os.environ, QUARTZ_V12_RULES_PROBE="1"),
    ) as p:

        def rpc(cmd, **kw):
            p.stdin.write(json.dumps(dict(cmd=cmd, **kw)) + "\n")
            p.stdin.flush()
            return json.loads(p.stdout.readline())

        try:
            yield rpc
        finally:
            p.stdin.close()
            p.wait(timeout=5)


def attacks(binary):
    with session(binary) as q:

        def state(fen):
            return q("chess_state", game="chess", fen=fen)

        def apply(fen, mv):
            return q("chess_apply", game="chess", fen=fen, move_uci=mv)

        dead = "4k3/8/8/8/8/8/8/4K3 w - - 0 1"
        old = "4k3/8/8/8/8/8/8/R3K3 w - - 150 76"
        castle = "4k3/8/8/8/8/8/8/5K1R w H - 0 1"
        frozen = state(dead)
        finished = state(old)
        rook = apply(castle, "f1h1")
        king = apply(castle, "f1g1")
        offers = state(castle)
        after = apply("4k3/8/8/8/8/8/8/R3K3 w - - 149 75", "a1a2")
        return dict(
            malformed_rejected=state("not a fen").get("status") == "error",
            dead_no_moves=frozen["terminal"]
            and not frozen["legal_moves"]
            and not frozen["legal_actions"],
            dead_immutable=apply(dead, "e1e2").get("status") == "error",
            auto75_no_moves=finished["terminal"] and not finished["legal_moves"],
            auto75_immutable=apply(old, "a1a2").get("status") == "error",
            auto75_on_step=after["terminal"] and not after["legal_moves"],
            no_960_collision=len(offers["legal_moves"])
            == len(set(offers["legal_moves"])),
            distinct_960=rook.get("fen", "").split(" ")[0].endswith("/5RK1")
            and king.get("fen", "").split(" ")[0].endswith("/6KR"),
            double_push=apply(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4"
            )
            .get("fen", "")
            .endswith(" b KQkq e3 0 1"),
        )


def parity(before, after, data):
    import chess

    require(chess.__version__ == "1.11.2", "different chess")
    out = {}
    with session(before) as old, session(after) as new, engine(after) as typed:
        for mode, expected in (("mix", 16), ("arena", 112)):
            s = Counter()
            src = data / mode
            plan = json.loads((src / "plan.json").read_text())
            require(plan["binary"] == digest(before), "pilot identity")
            files = sorted(src.glob("game*.gz"))
            require(len(files) == expected, "partial pilot")
            ids = []
            for j, path in enumerate(files):
                require(path.name == f"game{j:03d}.gz", "gap")
                row = json.loads(gzip.open(path).read())
                g = row["game"]
                require(
                    row["hash"] == fingerprint(g)
                    and row["protocol"]
                    == fingerprint(
                        [plan, g["index"], g["seat"], g["actors"], g["clock"]]
                    ),
                    "receipt",
                )
                ids.append(row["hash"])
                moves = g["moves"]
                b = chess.Board()
                z = replay(typed, b, [chess.Move.from_uci(m) for m in moves], s, {})
                require(
                    z
                    and z.termination.name == g["termination"]
                    and g["winner"]
                    == (0 if z.winner is None else 1 if z.winner else -1),
                    "terminal",
                )
                offset = len(moves) - len(g["turns"])
                require(
                    moves[:offset] == plan["ops"][mode][g["index"]]["moves"], "opening"
                )
                # The primary route is strict UCI from startpos. Compare both
                # releases against python-chess at the opening and last live ply.
                for i in sorted({offset, len(moves) - 1}):
                    prefix = moves[:i]
                    req = dict(game="chess", moves=prefix, diagnostic_legal_only=True)
                    a = old("move", **req)
                    r = new("move", **req)
                    require(a == r and "actions" in a, "move protocol drift")
                    x = chess.Board()
                    for m in prefix:
                        x.push_uci(m)
                    require(
                        {(i, label) for i, (_, label) in r["actions"]}
                        == {(index(m), m.uci()) for m in x.legal_moves},
                        "move mismatch",
                    )
                    s["paired_move_probes"] += 1
                for token, t in zip(moves[offset:], g["turns"], strict=True):
                    require(
                        token == t["move"]
                        and index(chess.Move.from_uci(token)) == t["idx"],
                        "archived policy index",
                    )
                s["games"] += 1
                s["plies"] += len(moves)
            out[mode] = dict(s, records=fingerprint(ids))
    return out


def main():
    p = argparse.ArgumentParser()
    for arg in ("before", "after", "data", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    fixed = attacks(args.after)
    require(all(fixed.values()), fixed)
    result = dict(
        before=digest(args.before),
        after=digest(args.after),
        source=digest(Path(__file__)),
        server=digest(ROOT / "src/mcts_server.rs"),
        baseline=attacks(args.before),
        patched=fixed,
        replay=parity(args.before, args.after, args.data),
    )
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
