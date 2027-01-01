"""Independent CPU replay of alpha.3 exact certificates. Fixed-size grid rules."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import argparse
import gzip
import json
from pathlib import Path
import subprocess

from .dev_replay import DEV, digest, fingerprint, require

SIZE = {"othello6": 6, "othello8": 8, "hex5": 5, "gomoku7": 7, "gravity_connect4": 7}
RAW = "ccd9f7cbfc9304ba3c17a9f300ecc87311f0830c7b21c193285db782f0cf4a10"
PANEL = "7be7382ca4dc56acc7f764fae01ec3afbe5c31e7439584ed1e49d578389afb15"
DIRECTIONS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


@lru_cache(maxsize=None)
def rays(n, height):
    def ray(i, dr, dc):
        r, c = divmod(i, n)
        while 0 <= r + dr < height and 0 <= c + dc < n:
            r += dr
            c += dc
            yield r * n + c

    return [tuple(tuple(ray(i, *d)) for d in DIRECTIONS) for i in range(n * height)]


def start(lane):
    n = SIZE[lane]
    board = bytearray(42 if lane == "gravity_connect4" else n * n)
    if lane.startswith("othello"):
        j = (n // 2 - 1) * (n + 1)
        board[j] = board[j + n + 1] = 2
        board[j + 1] = board[j + n] = 1
    return bytes(board)


def discs(board, who, n):
    result = {}
    paths = rays(n, n)
    for i, v in enumerate(board):
        if v:
            continue
        changes = []
        for line in paths[i]:
            for length, j in enumerate(line):
                if board[j] == 3 - who:
                    continue
                if board[j] == who:
                    changes.extend(line[:length])
                break
        if changes:
            child = bytearray(board)
            child[i] = who
            for j in changes:
                child[j] = who
            result[i] = bytes(child)
    return result


def won(lane, board, who, i):
    if lane == "hex5":
        # Flood the component containing the last move. Only it can span now.
        todo, seen = [i], {i}
        while todo:
            j = todo.pop()
            for line, (dr, dc) in zip(rays(5, 5)[j], DIRECTIONS):
                if abs(dr + dc) == 2 or not line:
                    continue
                k = line[0]
                if k not in seen and board[k] == who:
                    todo.append(k)
                    seen.add(k)
        edges = {j // 5 if who == 1 else j % 5 for j in seen}
        return {0, 4} <= edges
    lines = rays(7, len(board) // 7)[i]
    for d in range(4):
        count = 1
        for line in (lines[d], lines[7 - d]):
            for j in line:
                if board[j] != who:
                    break
                count += 1
        if count >= 4:
            return True
    return False


def options(lane, board, who):
    if lane.startswith("othello"):
        n = SIZE[lane]
        actions = discs(board, who, n)
        if not actions and discs(board, 3 - who, n):
            return {n * n: board}
        return actions
    children = {}
    for i, token in enumerate(board):
        if token:
            continue
        a = i % 7 if lane == "gravity_connect4" else i
        if a in children:
            continue
        child = board[:i] + bytes([who]) + board[i + 1 :]
        children[a] = None if won(lane, child, who, i) else child
    return children


def recover(lane, moves):
    board = start(lane)
    who = 1
    for a in moves:
        require(board is not None and type(a) is int, "terminal prefix")
        children = options(lane, board, who)
        require(a in children, "illegal move")
        board = children[a]
        who = 3 - who
    return board, who


@lru_cache(maxsize=65536)
def solve(lane, board, who):
    if board is None:
        return -1
    children = options(lane, board, who)
    if not children:
        if lane.startswith("othello"):
            diff = board.count(who) - board.count(3 - who)
            return (diff > 0) - (diff < 0)
        require(lane != "hex5", "full board without a connection")
        return 0
    value = -1
    for child in children.values():
        value = max(value, -solve(lane, child, 3 - who))
        if value == 1:
            break
    return value


def table(lane, board, who):
    require(board is not None and 1 <= board.count(0) <= 8, "late nonterminal required")
    values = {
        a: -solve(lane, child, 3 - who)
        for a, child in options(lane, board, who).items()
    }
    require(values, "empty root")
    return values


def unique(policy):
    best = max(policy.values())
    ids = [i for i, v in policy.items() if v == best]
    return ids[0] if len(ids) == 1 else None


def policy(row, values):
    """Derive the repaired policy directly from the exact optimal action set."""
    weights = {a: Fraction(w) for a, w in row["visits"]}
    z = sum(weights.values())
    require(
        len(weights) == len(row["visits"])
        and abs(z - 1) < 1e-5
        and set(weights) <= values.keys()
        and min(weights.values()) >= 0,
        "bad visits",
    )
    p = {a: weights.get(a, Fraction()) / z for a in values}
    peak = max(values.values())
    best = [a for a, v in values.items() if v == peak]
    bonus = (1 - sum(p[i] for i in best)) / len(best)
    q = {a: p[a] + bonus for a in best}
    a, b = unique(p), unique(q)
    strict = a is not None and b is not None and a != b
    gain = peak - sum(p[i] * v for i, v in values.items())
    require(
        (row["original"], row["corrected"], row["strict"]) == (a, b, strict)
        and gain == Fraction(row["gain"])
        and row["value"] == peak
        and sum(q.values()) == 1,
        "target mismatch",
    )
    if strict:
        require(row["chosen"] == a and values[a] < values[b] == peak, "wrong reversal")
    return dict(
        before=a,
        after=b,
        strict=strict,
        delta=values[b] - values[a] if strict else None,
        gain=str(gain),
        unique_best=len(best) == 1,
    )


def intervals(lane, board, who, depth):
    """Independent lower/upper backup for the remaining midgame C4 rows."""
    if board is None:
        return -1, -1
    if not board.count(0):
        return 0, 0
    if depth == 0:
        return -1, 1
    children = [
        intervals(lane, c, 3 - who, depth - 1)
        for c in options(lane, board, who).values()
    ]
    return -min(hi for lo, hi in children), -min(lo for lo, hi in children)


def check_panel(rows):
    summary = defaultdict(Counter)
    strict = []
    seen = set()
    for r in rows:
        k = r["lane"]
        board, who = recover(k, r["moves"])
        key = (k, r["orbit"])
        require(
            key not in seen and r["player"] == (1 if who == 1 else -1),
            "duplicate or wrong player",
        )
        seen.add(key)
        count = summary[k + "/" + r["role"]]
        if board.count(0) > 8:
            require(
                k == "gravity_connect4" and not r["strict"] and "exact_nodes" not in r,
                "midgame",
            )
            bounds = []
            for i, child in options(k, board, who).items():
                lo, hi = intervals(k, child, 3 - who, 2)
                bounds.append([i, -hi, -lo])
            require(sorted(bounds) == r["bounds"], "midgame bounds")
            count.update(midgame=1, midgame_actions=len(bounds))
            continue
        values = table(k, board, who)
        require(
            [[a, v, v] for a, v in sorted(values.items())] == r["bounds"], "root values"
        )
        report = policy(r, values)
        count.update(exact=1, actions=len(values), strict=int(report["strict"]))
        if report["strict"]:
            strict.append(
                dict(
                    lane=k,
                    gid=r["gid"],
                    role=r["role"],
                    ply=len(r["moves"]),
                    values=values,
                    **report,
                )
            )
            count.update(strict_actions=len(values), delta=report["delta"])
    require(len(rows) == 209 and len(strict) == 31, "coverage")
    return dict(summary=dict(summary), strict=strict)


def replay(rows, raw, solver):
    require(
        digest(raw) == RAW
        and digest(solver)
        == "bd976b646ead05b7dd00d44a29fdbf183f45d0d307c788df1f6e9808a78afd7a",
        "raw or solver",
    )
    selected = {(r["lane"], r["gid"], len(r["moves"])): r for r in rows}
    counter = defaultdict(Counter)
    traces = []
    with gzip.open(raw, "rt") as src:
        for g in map(json.loads, src):
            k = g["lane"]
            counts = counter[k]
            counts.update(games=1)
            board, who = recover(k, g["rows"][0]["moves"])
            for r in g["rows"]:
                moves = r["moves"]
                require(
                    moves == g["moves"][: len(moves)]
                    and g["moves"][len(moves)] == r["chosen"]
                    and r["player"] == (1 if who == 1 else -1),
                    "prefix",
                )
                legal = options(k, board, who)
                require(
                    sorted(legal) == [i for i, lo, hi in r["bounds"]]
                    and r["chosen"] in legal,
                    "legal set",
                )
                row = selected.pop((k, g["gid"], len(moves)), None)
                if row:
                    require(
                        all(
                            row[field] == r[field]
                            for field in (
                                "moves",
                                "chosen",
                                "visits",
                                "player",
                                "orbit",
                                "sims",
                                "z",
                            )
                        )
                        and row["role"] == g["role"],
                        "selection binding",
                    )
                counts.update(positions=1)
                if board.count(0) <= 8:
                    v = table(k, board, who)
                    require(
                        all(lo <= v[a] <= hi for a, lo, hi in r["bounds"]),
                        "shallow enclosure",
                    )
                    traces.append(
                        (
                            " ".join([k, *map(str, moves)]),
                            [[a, y, y] for a, y in sorted(v.items())],
                        )
                    )
                    counts.update(late=1, actions=len(v))
                board, who = legal[r["chosen"]], 3 - who
            require(board is None or not options(k, board, who), "nonterminal")
    require(not selected and len(traces) == 1814, "unmatched records")
    output = subprocess.run(
        [str(solver.resolve())],
        input="".join(s + "\n" for s, _ in traces),
        text=True,
        capture_output=True,
        check=True,
    )
    nodes = 0
    for line, (_, v) in zip(output.stdout.splitlines(), traces, strict=True):
        n, other = json.loads(line)
        require(other == v, "Rust/CPU disagreement")
        nodes += n
    require(nodes == 468841, "work")
    return dict(
        raw=RAW,
        solver=digest(solver),
        nodes=nodes,
        values=fingerprint(traces),
        counters=dict(counter),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--solver", type=Path)
    args = parser.parse_args()
    require(
        digest(args.panel) == PANEL and bool(args.raw) == bool(args.solver),
        "panel or arguments",
    )
    rows = json.loads(args.panel.read_text())
    report = dict(
        **DEV, source=digest(Path(__file__)), panel=PANEL, **check_panel(rows)
    )
    if args.raw:
        report["archive"] = replay(rows, args.raw, args.solver)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
