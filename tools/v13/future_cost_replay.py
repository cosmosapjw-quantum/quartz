"""Independently reconstruct every non-Othello transferred interval.

All roots and their one-move children are nonterminal, and more than three
spaces remain. An immediate opposing win fixes the value to -1. Else a win
against every reply fixes it to +1. Otherwise the horizon leaves [-1,1].
"""

from pathlib import Path
from collections import Counter
import json
import sys
from .dev_replay import digest, require, DEV
from .future_cost_mid import PIN


def options(lane, history):
    if lane == "gravity_connect4":
        h = [0] * 7
        route = []
        for a in history:
            require(h[a] < 6, "overflow")
            route.append(a + 7 * h[a])
            h[a] += 1
        return {i: i + 7 * z for i, z in enumerate(h) if z < 6}, route
    require(lane in ("gomoku7", "hex5"), "rule")
    return {
        i: i for i in range(25 if lane == "hex5" else 49) if i not in history
    }, history


def won(stones, last, turn, hex_game):
    if hex_game:
        seen = set()
        work = list(stones.intersection(range(5) if turn == 1 else range(0, 25, 5)))
        while work:
            z = work.pop()
            if z in seen:
                continue
            seen.add(z)
            x, y = divmod(z, 5)
            if (x if turn == 1 else y) == 4:
                return True
            for i, j in (
                (x - 1, y),
                (x + 1, y),
                (x, y - 1),
                (x, y + 1),
                (x + 1, y - 1),
                (x - 1, y + 1),
            ):
                if 0 <= i < 5 and 0 <= j < 5 and 5 * i + j in stones:
                    work.append(5 * i + j)
        return False
    x, y = divmod(last, 7)
    for u, v in ((1, 0), (0, 1), (1, 1), (1, -1)):
        length = 1
        for side in (-1, 1):
            i, j = x + side * u, y + side * v
            while 0 <= i < 7 and 0 <= j < 7 and 7 * i + j in stones:
                length += 1
                i += side * u
                j += side * v
        if length >= 4:
            return True
    return False


def bounds(lane, x):
    h = x["moves"]
    opts, route = options(lane, h)
    turn = x["player"]
    require(
        turn == (-1) ** len(h)
        and len(route) == len(set(route))
        and set(opts) == set(x["legal"]),
        "state",
    )
    who = set(route[len(route) % 2 :: 2])
    foe = set(route) - who
    hex_game = lane == "hex5"
    for a in x["legal"]:
        ours = who | {opts[a]}
        require(not won(ours, opts[a], turn, hex_game), "immediate")
        all_win = True
        for b, place in options(lane, h + [a])[0].items():
            if won(foe | {place}, place, -turn, hex_game):
                yield [a, -1, -1]
                break
            if all_win and not any(
                won(ours | {t}, t, turn, hex_game)
                for t in options(lane, h + [a, b])[0].values()
            ):
                all_win = False
        else:
            yield [a, 1 if all_win else -1, 1]


def run(root):
    p = root.parent / "panel/positions.json"
    raw = root / "mid.json"
    d = json.loads(raw.read_text())
    require(d["panel"] == digest(p) == PIN, "transfer")
    stats = {}
    for lane, rows in json.loads(p.read_text()).items():
        c = Counter()
        for x, y in zip(rows, d["lanes"][lane], strict=True):
            require(all(x[k] == y[k] for k in ("seed", "i", "orbit")), "case")
            b = y["bounds"]
            chosen = y["chosen_idx"]
            if lane.startswith("othello"):
                require(chosen is None, "unaudited")
            else:
                require(list(bounds(lane, x)) == b, "proof")
                c["replayed_actions"] += len(b)
            robust = [a for a, lo, _ in b if all(a == z or hi <= lo for z, _, hi in b)]
            require(chosen == (robust[0] if robust else None), "decision")
            c["cases"] += 1
            c["nodes"] += y["nodes"]
            c["check_ns"] += y["check_ns"]
            if chosen is not None:
                c["skip"] += 1
                c[
                    "loss"
                    if all(hi == -1 for _, _, hi in b)
                    else "win"
                    if any(lo == 1 for _, lo, _ in b)
                    else "unique"
                ] += 1
        stats[lane] = dict(c)
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        panel=PIN,
        decisions=digest(raw),
        lanes=stats,
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
