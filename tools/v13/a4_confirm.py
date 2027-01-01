"""Independent flat-grid, minimax, feature and cohort replay for A4VARIETY."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import struct

from . import a3_confirm as grid
from .dev_replay import DEV, digest, fingerprint, require

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha4-20270101"


@lru_cache(maxsize=None)
def perms(k):
    """Index permutations of only legal symmetries, independent of NumPy."""
    n = grid.SIZE[k]
    m = len(grid.start(k))
    p = tuple(range(m))
    if k == "hex5":
        return p, p[::-1]
    out = []
    for _ in range(1 if k == "gravity_connect4" else 4):
        out.extend([p, tuple(p[i // n * n + n - 1 - i % n] for i in range(m))])
        if m == n * n:
            p = tuple(p[(n - 1 - i % n) * n + i // n] for i in range(m))
    return out


def orbits(k, moves, board, who, legal):
    """Rebuild the v174 plane orbit. Also compare current board and side alone."""
    n = len(board)
    cells = bytearray(board)
    planes = []
    for lag in range(8 if k == "gomoku7" else 1):
        if lag and lag <= len(moves):
            cells[moves[-lag]] = 0
        planes.extend([[a == side for a in cells] for side in (who, 3 - who)])
    if k.startswith("othello"):
        planes.extend([[i in legal for i in range(n)], [1 if who == 1 else -1] * n])
    elif k == "gomoku7":
        planes.append([int(who == 1)] * n)
    raw = min(
        struct.pack(f"<{len(planes) * n}f", *(plane[i] for plane in planes for i in p))
        for p in perms(k)
    )
    body = min(bytes(board[i] for i in p) for p in perms(k))
    return hashlib.blake2b(raw, digest_size=16).hexdigest(), (k, who, body)


def verify(row, board, who):
    k = row["lane"]
    gid = row["gid"]
    require(
        type(gid) is int
        and 0 <= gid < 96
        and row["role"] == ("train" if gid < 72 else "eval"),
        "split",
    )
    require(type(row["player"]) is int and row["player"] == 3 - 2 * who, "side")
    values = grid.table(k, board, who)
    require(
        all(type(x) is int for triple in row["bounds"] for x in triple)
        and [[i, v, v] for i, v in sorted(values.items())] == row["bounds"],
        "action values",
    )
    orbit, body = orbits(k, row["moves"], board, who, values)
    require(orbit == row["orbit"], "feature orbit")
    require(
        type(row["chosen"]) is int
        and row["chosen"] in values
        and type(row["strict"]) is bool
        and all(
            type(a) is int and type(w) in (float, int) and 0 <= w <= 1
            for a, w in row["visits"]
        )
        and all(
            row[key] is None or type(row[key]) is int
            for key in ("original", "corrected")
        ),
        "action",
    )
    report = grid.policy(row, values)
    peak = max(values.values())
    best = [a for a, v in values.items() if v == peak]
    require(row["z"] == peak and row["survivors"] == len(best), "value label")
    p = {i: Fraction(x) for i, x in row["visits"]}
    mass = sum(p.values())
    p = {i: p.get(i, Fraction()) / mass for i in values}
    z = sum(p[i] for i in best)
    pr = {i: p[i] / z if z else Fraction(1, len(best)) for i in best}
    tr = {i: p[i] + (1 - z) / len(best) for i in best}
    require(
        sum(pr.values()) == sum(tr.values()) == 1
        and (pr != tr) is row["distinct"]
        and Fraction(row["conditional_min"]) == Fraction(report["gain"]),
        "conditional",
    )
    return report, body


def groups(rows):
    sets = defaultdict(list)
    for row in rows:
        sets[row["lane"], row["gid"]].append(row)
    return sets


def family(k, rows):
    """A prefix and every nonterminal legal child, including forced passes."""
    root = min(rows, key=lambda r: len(r["moves"]))
    moves = root["moves"]
    board, who = grid.recover(k, moves)
    require(board is not None and board.count(0) == 8, "root vacancy count")
    branches = grid.options(k, board, who)
    expected = {tuple(moves): (board, who)}
    for a, child in branches.items():
        if child is not None and grid.options(k, child, 3 - who):
            expected[(*moves, a)] = (child, 3 - who)
    require(
        len(expected) == len(rows)
        and set(expected) == {tuple(r["moves"]) for r in rows},
        "sibling coverage",
    )
    return expected


def audit(rows, all_rows=False):
    by_group = groups(rows)
    if all_rows:
        require(
            set(by_group) == {(k, gid) for k in grid.SIZE for gid in range(96)},
            "480 prefixes",
        )
    counts = defaultdict(Counter)
    board_roles = defaultdict(set)
    by_orbit = defaultdict(set)
    reversals = []
    for (k, gid), rr in by_group.items():
        states = family(k, rr) if all_rows else {}
        for row in rr:
            board, who = (
                states[tuple(row["moves"])]
                if all_rows
                else grid.recover(k, row["moves"])
            )
            report, body = verify(row, board, who)
            role = row["role"]
            key = (k, row["orbit"])
            by_orbit[key].add(gid)
            board_roles[body].add(role)
            gain = Fraction(report["gain"])
            if not all_rows:
                require(gain > 0, "zero-gain selection")
            c = counts[k + "/" + role]
            c.update(
                roots=1,
                actions=len(row["bounds"]),
                positive=int(gain > 0),
                unique_raw=int(report["before"] is not None),
                chosen_mismatch=int(
                    report["before"] is not None and report["before"] != row["chosen"]
                ),
                strict=int(report["strict"]),
                different=int(row["distinct"]),
                delta=report["delta"] or 0,
            )
            if report["strict"]:
                reversals.append(
                    dict(lane=k, gid=gid, role=role, orbit=row["orbit"], **report)
                )
    if not all_rows:
        require(len(by_orbit) == len(rows), "duplicate orbit")
    summary = dict(
        rows=len(rows),
        groups=len(by_group),
        actions=sum(v["actions"] for v in counts.values()),
        unique_raw=sum(c["unique_raw"] for c in counts.values()),
        chosen_mismatch=sum(c["chosen_mismatch"] for c in counts.values()),
        strict=len(reversals),
        strict_groups=len({(r["lane"], r["gid"]) for r in reversals}),
        cross_group_orbits=sum(len(y) > 1 for y in by_orbit.values()),
        cross_role_boards=sum(len(y) > 1 for y in board_roles.values()),
        counts=dict(counts),
    )
    if not all_rows:
        require(not summary["cross_role_boards"], "cross-role board collision")
        summary["reversals"] = reversals
    return summary, by_orbit


def replay(raw, blocked, panel):
    with gzip.open(raw, "rt") as f:
        rows = list(map(json.loads, f))
    info, by_orbit = audit(rows, all_rows=True)
    history = {k: set(oo) for k, oo in json.loads(blocked.read_text()).items()}
    plan = json.loads(raw.with_name("opens.json").read_text())
    meta = json.loads(raw.with_name("DATA.json").read_text())
    require(
        digest(blocked) == plan["exclusion"]
        and digest(raw) == meta["raw"]
        and fingerprint(panel) == meta["panel"]
        and fingerprint(plan) == meta["opens"]
        and digest(DOC / "PROTOCOL.md") == plan["protocol"],
        "frozen data",
    )
    expected = []
    for j, k in enumerate(
        ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
    ):
        require(len(plan["groups"][k]) == 96, "prefix count")
        for gid, hh in enumerate(plan["groups"][k]):
            for i, m in enumerate(hh):
                expected.append((k, gid, i, 24010000 + j * 100000 + gid * 100 + i, m))
    require(
        expected
        == [(r["lane"], r["gid"], r["index"], r["seed"], r["moves"]) for r in rows],
        "order or seeds",
    )
    first = {}
    for row in rows:
        key = row["lane"], row["orbit"]
        first.setdefault(key, row)
    elig = [
        r
        for (k, orbit), r in first.items()
        if orbit not in history[k]
        and len(by_orbit[k, orbit]) == 1
        and Fraction(r["gain"]) > 0
    ]
    require(fingerprint(elig) == fingerprint(panel), "retention")
    return dict(raw=digest(raw), blocked=digest(blocked), eligible=len(elig), **info)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, help="Local raw.gz and blocked.json directory")
    args = ap.parse_args()
    src = DOC / "rows.json"
    rows = json.loads(src.read_text())
    out = dict(
        **DEV,
        panel=digest(src),
        source=digest(Path(__file__)),
        grid=digest(Path(grid.__file__)),
        selected=audit(rows)[0],
    )
    if args.data:
        out["archive"] = replay(args.data / "raw.gz", args.data / "blocked.json", rows)
    print(json.dumps(out, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
