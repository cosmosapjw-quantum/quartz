"""Independent Lo Shu negamax and work audit for P1-E. No QUARTZ imports."""

import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

SQUARE = (8, 1, 6, 3, 5, 7, 4, 9, 2)
FIELDS = (
    "blocks",
    "sims_total",
    "gpu_blocks",
    "visit_probs",
    "root_value",
    "chosen_idx",
)


@lru_cache(None)
def value(mine, other):
    if any(sum(t) == 15 for t in itertools.combinations(other, 3)):
        return -1
    return max(
        (-value(other, mine | {x}) for x in set(SQUARE) - mine - other), default=0
    )


def regret(moves, pick):
    assert pick not in moves and 0 <= pick < 9
    a, b = [
        frozenset(SQUARE[p] for p in moves[i::2])
        for i in (len(moves) % 2, 1 - len(moves) % 2)
    ]
    return value(a, b) + value(b, a | {SQUARE[pick]})


def rows(z):
    w = z["work"]
    n = sum(x for x, _ in w["graphs"])
    slots = sum(y for _, y in w["graphs"])
    assert w["real_rows"] == sum(w["requests"]) == n > 0 and w["uniform_rows"] == 0
    assert slots == w["slots"] >= n and z["gpu_blocks"] > 0
    return n, slots, len(w["requests"])


def verify(folder):
    report = json.loads((folder / "tree.json").read_text())

    def read(name):
        data = (folder / (name + ".jsonl")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == report[name]
        return iter(map(json.loads, data.splitlines()))

    live, ref = read("live"), read("frozen")
    elapsed = defaultdict(list)
    scores = defaultdict(Counter)
    work = defaultdict(Counter)
    by_pair = defaultdict(Counter)
    seen = set()
    picks = defaultdict(lambda: defaultdict(list))
    for k, t in itertools.product(range(8), range(42)):
        c = next(ref)
        assert c["tag"] == [k, t]
        rs = []
        for side in ("short", "long"):
            vals = [
                regret(r["moves"], a["chosen_idx"])
                for r, a in zip(c["rows"], c[side], strict=True)
            ]
            rs.append(vals)
            scores[k]["all_" + side] += sum(vals)
        scores[k]["oracle"] += min(rs[0][0] + rs[1][1], rs[1][0] + rs[0][1])
        for _ in range(6):
            a, b = next(live), next(live)
            m = a["tag"][2]
            assert a["tag"] == b["tag"] == [k, t, m] and (k, t, m) not in seen
            seen.add((k, t, m))
            j = a["ticket"]["j"]
            assert j == int(a["ticket"]["scores"][1] > a["ticket"]["scores"][0])
            picks[k][m].append(j)
            elapsed[m].append(a["decide_ns"] / 1000)
            assert len(b["actual"]) == len(a["group"]) == 2
            for h in range(2):
                st = a["group"][h]
                z = b["actual"][h]
                src = c["long" if h == j else "short"][h]
                assert all(st[x] == v for x, v in c["rows"][h].items())
                assert all(
                    st["short"][x] == c["short"][h][x] and z[x] == src[x]
                    for x in FIELDS
                )
                assert z["work"] == src["work"]
                assert z["sims_total"] == (160 if h == j else 32)
                loss = regret(st["moves"], z["chosen_idx"])
                scores[k][m] += loss
                by_pair[t][m] += loss
                n, s, batch = rows(z)
                w = work[m]
                w.update(real_rows=n, slots=s, calls=batch)
                for r in [c["short"][h]] + ([src] if j == h else []):
                    n, s, batch = rows(r)
                    w.update(restart_rows=n, restart_slots=s, restart_calls=batch)
    assert next(live, None) is next(ref, None) is None and len(seen) == 2016
    assert len(report["results"]) == 8 and len(work) == 6
    for k, z in enumerate(report["results"]):
        assert scores[k] == z["regret"] and picks[k] == z["picks"] and k == z["k"]
    for m in work:
        assert (
            work[m] == Counter(report["work"][m])
            and report["work"][m]["uniform_rows"] == 0
        )
    totals = sum(scores.values(), Counter())
    assert totals == report["totals"]
    print("verified", len(seen), "pairs", dict(totals))
    print("median_decision_us", {m: statistics.median(x) for m, x in elapsed.items()})
    for m in work:
        print(
            m,
            "minus neural_value per pair",
            dict(Counter(g[m] - g["neural_value"] for g in by_pair.values())),
        )
    print("worker", dict(work))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verify without -O")
    verify(Path(sys.argv[1]))
