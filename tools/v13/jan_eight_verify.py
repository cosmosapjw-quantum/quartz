"""Independent coordinate-based minimax. No Rust state, game code, or learned values."""

from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
from .deep_capture import LANES
from . import dev_replay as d
from .dev_replay import require


def solve(row):
    lane = row["lane"]
    o = lane.startswith("othello")
    h = lane == "hex5"
    g = lane == "gravity_connect4"
    n = int(lane[-1]) if o else 5 if h else 7
    length = (6 if g else n) * n
    rays = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c]

    def scan(a, di, dj):
        i, j = divmod(a, n)
        while True:
            i += di
            j += dj
            if i < 0 or i >= length // n or j < 0 or j >= n:
                break
            yield i * n + j

    def choices(s, p):
        dest = {}
        if g:
            for j in range(7):
                z = next((i for i in range(j, length, 7) if not s[i]), None)
                if z is not None:
                    dest[j] = (z,)
            return dest
        for a in range(length):
            if s[a]:
                continue
            if not o:
                dest[a] = (a,)
                continue
            captured = []
            for r, c in rays:
                run = []
                for u in scan(a, r, c):
                    if s[u] == -p:
                        run.append(u)
                        continue
                    if s[u] == p:
                        captured.extend(run)
                    break
            if captured:
                dest[a] = [a] + captured
        return dest

    def play(s, z, p):
        q = list(s)
        for j in z:
            q[j] = p
        return tuple(q)

    def won(s, a, p):
        if h:
            todo = [
                j for j in (range(n) if p == 1 else range(0, length, n)) if s[j] == p
            ]
            seen = set(todo)
            while todo:
                u = todo.pop()
                if (u // n if p == 1 else u % n) == n - 1:
                    return True
                for x, y in rays:
                    if x == y:
                        continue
                    w = next(scan(u, x, y), None)
                    if w is not None and w not in seen and s[w] == p:
                        todo.append(w)
                        seen.add(w)
        elif not o:
            for x, y in ((1, 0), (0, 1), (1, 1), (1, -1)):
                count = 1
                for f in [1, -1]:
                    for j in scan(a, x * f, y * f):
                        if s[j] != p:
                            break
                        count += 1
                if count >= 4:
                    return True
        return False

    @lru_cache(None)
    def value(s, p):
        actions = choices(s, p)
        if not actions:
            if o and choices(s, -p):
                return -value(s, -p)
            v = p * sum(s) if o else 0
            return int(v > 0) - int(v < 0)
        best = -1
        for z in actions.values():
            best = max(best, action(s, p, z))
            if best == 1:
                break
        return best

    def action(s, p, z):
        t = play(s, z, p)
        return 1 if won(t, z[0], p) else -value(t, -p)

    board = [0] * length
    if o:
        b = n // 2
        for i in (b - 1, b):
            for j in (b - 1, b):
                board[i * n + j] = -1 if i == j else 1
    s = tuple(board)
    p = 1
    for a in row["moves"]:
        nxt = choices(s, p)
        if not nxt:
            require(o and a == length and choices(s, -p), "invalid pass")
        else:
            z = nxt[a]
            s = play(s, z, p)
            require(not won(s, z[0], p), "terminal history")
        p = -p
    require(p == row["player"] and s.count(0) == 8, "panel geometry")
    legal = choices(s, p)
    require(
        len(legal) == len(row["legal"]) and len(legal) >= 2,
        "duplicate action or invalid root",
    )
    for z in legal.values():
        child = play(s, z, p)
        require(
            not won(child, z[0], p)
            and (not o or choices(child, -p) or choices(child, p)),
            "immediate terminal",
        )
    scores = {a: action(s, p, z) for a, z in legal.items()}
    require(
        scores == dict(zip(row["legal"], row["values"], strict=True)), "independent WDL"
    )
    value.cache_clear()
    return len(scores), (lane, s, p)


RAW = d.OUT / "jan01/eight/new"
EXPECTED = "f44010745d26f0632169d63716393baa32ffa590f8e704bf4232ac44363eabcf"


def main():
    origin = json.loads((RAW / "origin.json").read_text())
    require(
        origin["panel"] == EXPECTED == d.digest(RAW / "panel.jsonl")
        and origin["oracle"] == d.digest(Path(__file__).with_name("jan_eight.rs"))
        and origin["builder"] == d.digest(Path(__file__).with_name("jan_eight.py")),
        "panel provenance",
    )
    rows = [json.loads(line) for line in (RAW / "panel.jsonl").read_text().splitlines()]
    require(len(rows) == 1280, "panel size")
    independent = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for lane in LANES:
            block = [r for r in rows if r["lane"] == lane]
            checked = list(pool.map(solve, block, chunksize=4))
            require(
                len(block) == len({key for n, key in checked}) == 256, "duplicate board"
            )
            independent.append([lane, len(block), sum(n for n, key in checked)])
            print(independent[-1], flush=True)
    report = dict(
        **d.DEV,
        origin=origin,
        cases=len(rows),
        independent=independent,
        empty=8,
        varying_wdl={
            k: sum(r["lane"] == k and len(set(r["values"])) > 1 for r in rows)
            for k in LANES
        },
        player_plus={
            k: sum(r["lane"] == k and r["player"] == 1 for r in rows) for k in LANES
        },
        seeds=dict(zip(LANES, range(410010, 410015), strict=True)),
        verifier=d.digest(Path(__file__)),
    )
    dest = RAW.parent / "eight_checked.json"
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if dest.exists():
        require(dest.read_text() == rendered, "result drift")
    else:
        with dest.open("x") as f:
            f.write(rendered)


if __name__ == "__main__":
    main()
