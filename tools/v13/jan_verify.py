"""Independent coordinate-based minimax. No Rust state, game code, or learned values."""

from functools import lru_cache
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
        return max(action(s, p, z) for z in actions.values())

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
    require(p == row["player"] and s.count(0) == 6, "panel geometry")
    scores = {a: action(s, p, z) for a, z in choices(s, p).items()}
    require(
        scores == dict(zip(row["legal"], row["values"], strict=True)), "independent WDL"
    )
    return len(scores)


if __name__ == "__main__":
    rows = [
        json.loads(line)
        for line in (d.OUT / "jan01/panel/six/panel.jsonl").read_text().splitlines()
    ]
    for lane in LANES:
        a = [r for r in rows if r["lane"] == lane]
        print(json.dumps([lane, len(a), sum(solve(r) for r in a)]), flush=True)
