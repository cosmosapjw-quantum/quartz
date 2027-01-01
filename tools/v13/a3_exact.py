"""A3EXACT. Counterfactual replay only. No new game result or training label."""

import argparse
from contextlib import closing
from fractions import Fraction
from functools import lru_cache
import gzip
import json
from pathlib import Path

from . import alpha_cause as old
from . import alpha_transport as trans
from .dev_replay import DEV, PersistentServerV13, digest, fingerprint, require

CAUSE = old.PLAY.with_name("CAUSE.json")
PIN = "4a8daa8b34884144db4e3eacd77c4342f56e4e9c8f64482ac46138c66985a2d1"
# History -> seed, opening, model, seat, proposal, veto, sparse visits, observed modes.
FIXTURES = {
    "66042553553232332665532261101": (
        4109203,
        1,
        "OO",
        -1,
        1,
        6,
        ((1, 0.3828125), (0, 0.294189453125), (4, 0.1328125), (6, 0.190185546875)),
        ("proof", "veto"),
    ),
    "21344441211224146160000006662": (
        4109203,
        2,
        "OO",
        -1,
        5,
        2,
        ((2, 0.33952125906944275), (6, 0.29189056158065796), (5, 0.3685881793498993)),
        ("veto",),
    ),
    "66042553553232332661131": (
        4109203,
        1,
        "CC",
        -1,
        1,
        2,
        (
            (4, 0.0538194440305233),
            (0, 0.1575520783662796),
            (1, 0.4006076455116272),
            (2, 0.1662326455116272),
            (5, 0.1280381977558136),
            (6, 0.09375),
        ),
        ("veto",),
    ),
    "21344441232213352201666664143315655": (
        4109201,
        2,
        "PR",
        -1,
        0,
        5,
        ((5, 0.411376953125), (0, 0.588623046875)),
        ("proof",),
    ),
    "66042553553232332663502251161": (
        4109203,
        1,
        "PR",
        -1,
        1,
        6,
        ((1, 0.447837769985199), (6, 0.21548986434936523), (0, 0.3366723656654358)),
        ("proof",),
    ),
}


def check_cases():
    require(digest(CAUSE) == PIN and digest(old.PLAY) == old.PIN, "pinned panel")
    seen = set()
    for record in json.loads(CAUSE.read_text())["records"]:
        if record["lane"] != old.C4:
            continue
        for mode, edits in record["edits"].items():
            for ply, edit in edits.items():
                h = "".join(map(str, edit["history"]))
                seed, rank, model, seat, a, b, _, modes = FIXTURES[h]
                key = tuple(record[k] for k in ("seed", "rank", "model", "seat"))
                require(
                    key == (seed, rank, model, seat)
                    and mode in modes
                    and (h, mode) not in seen
                    and int(ply) == len(h)
                    and (a, b) == (edit["before"], edit["after"])
                    and edit["exact"] == [-1, -1],
                    "frozen cases",
                )
                seen.add((h, mode))
    require(seen == {(h, m) for h, v in FIXTURES.items() for m in v[-1]}, "coverage")


def check_raw(directory, h):
    seed, rank, model, seat, a, b, visits, modes = FIXTURES[h]
    stem = f"{seed}-{old.C4}-{rank}"
    path = directory / (stem + ".jsonl.gz")
    sha = digest(path)
    require(sha == json.loads(old.PLAY.read_text())["raw"][stem]["stream"], "stream")
    with gzip.open(path, "rt") as f:
        games = [
            g for g in map(json.loads, f) if (g["model"], g["seat"]) == (model, seat)
        ]
    for mode in modes:
        (game,) = (g for g in games if g["mode"] == mode)
        (turn,) = (r for r in game["turns"] if r["ply"] == len(h))
        z = turn["response"]
        require(
            (game["seed"], game["lane"], game["rank"]) == (seed, old.C4, rank)
            and game["moves"][: len(h)] == list(map(int, h))
            and turn["actor"] == model
            and not z["gq4"]["skipped"]
            and z["gq4"]["mode"] == mode
            and z["gq4"]["first"] == a
            and z["chosen_idx"] == (a if mode == "proof" else b)
            and tuple(map(tuple, z["visit_probs"])) == visits,
            "fixed proposal and visits",
        )
    return sha


# Flat row-major byte grid, +1 for player 1 and -1 for player 2.
# Evaluate explicit winning segments and use max/min in player 1's frame.
SEGMENTS = [
    tuple(7 * (y + j * dy) + x + j * dx for j in range(4))
    for y in range(6)
    for x in range(7)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1))
    if 0 <= x + 3 * dx < 7 and 0 <= y + 3 * dy < 6
]
LINES = [
    [tuple(j for j in line if j != i) for line in SEGMENTS if i in line]
    for i in range(42)
]


def drop(board, a, token):
    i = a
    while i < 42 and board[i]:
        i += 7
    require(i < 42, "full column")
    won = any(board[j] == board[k] == board[m] == token for j, k, m in LINES[i])
    return board[:i] + bytes([token]) + board[i + 1 :], won


def bounds(history, depth=None):
    """Per-action exact interval at full depth, otherwise leave frontier unresolved."""
    require(23 <= len(history) < 42 and all(c in "0123456" for c in history), "endgame")
    if depth is None:
        depth = 42 - len(history)
    require(type(depth) is int and 1 <= depth <= 42 - len(history), "depth")
    board = bytes(42)
    player = 1
    for a in map(int, history):
        board, won = drop(board, a, player)
        require(not won, "terminal prefix")
        player = 3 - player

    def after(state, a, who, plies):
        child, won = drop(state, a, who)
        if won:
            value = 1 if who == 1 else -1
            return value, value
        if 0 not in child:
            return 0, 0
        if plies == 1:
            return -1, 1
        return solve(child, 3 - who, plies - 1)

    @lru_cache(maxsize=65536)
    def solve(state, who, plies):
        extreme = 1 if who == 1 else -1
        choose = max if who == 1 else min
        lo = hi = -extreme
        for i in range(7):
            if state[35 + i]:
                continue
            child_lo, child_hi = after(state, i, who, plies)
            lo, hi = choose(lo, child_lo), choose(hi, child_hi)
            if lo == hi == extreme:
                break
        return lo, hi

    table = {}
    for a in range(7):
        if not board[35 + a]:
            lo, hi = after(board, a, player, depth)
            table[a] = (lo, hi) if player == 1 else (-hi, -lo)
    solve.cache_clear()
    return table


@lru_cache(maxsize=128)
def checked(history):
    """Require the sentinel bitboard and independent grid solver to agree."""
    grid = bounds(history)
    bit = {a: old.exact4(list(map(int, history)), a)[0] for a in grid}
    require(all(grid[i] == (v, v) for i, v in bit.items()), "exact solvers differ")
    return bit


def valid(values, table):
    return (
        len(table) == len(values)
        and {r[0] for r in table} == values.keys()
        and all(
            type(a) is type(lo) is type(hi) is int and -1 <= lo <= values[a] <= hi <= 1
            for a, lo, hi in table
        )
    )


def guard(first, proposed, values, table):
    """Offline guard. Fall back to the original if a certificate is unsound."""
    if (
        not valid(values, table)
        or proposed not in values
        or values[proposed] < values[first]
    ):
        return first
    return proposed


def policies(visits, table):
    weights = {i: Fraction(w) for i, w in visits}
    total = sum(weights.values())
    require(total > 0 and len(visits) == len(weights), "visits")
    p = {i: w / total for i, w in weights.items()}
    q, gain = trans.transport(p, table)
    return p, q, gain


def replay(server, h, a, b, visits):
    request = dict(
        cmd="gq4_replay",
        game=old.C4,
        moves=list(map(int, h)),
        chosen_idx=a,
        visit_probs=visits,
        gq4_trace=True,
    )
    require(dict(visits)[a] == max(w for _, w in visits), "top visit")
    trace = {}
    for mode, expected in (("proof", a), ("veto", b)):
        response = server.send(dict(request, gq4=mode))["response"]
        g = response["gq4"]
        require(
            response["chosen_idx"] == expected
            and g["first"] == a
            and not g["skipped"]
            and g["mode"] == mode,
            "paired actions",
        )
        trace[mode] = g
    root = trace["proof"]["proof"]["bounds"]
    children = trace["veto"]["probes"]
    require(
        root == trace["veto"]["proof"]["bounds"]
        and not trace["proof"]["probes"]
        and len(children) == trace["veto"]["probes_count"],
        "paired intervals",
    )
    values = checked(h)
    depth = bounds(h, 4)
    require(valid(values, [[i, *r] for i, r in depth.items()]), "four-ply enclosure")
    require(guard(a, b, values, root) == b, "unsafe repair, use original proposal")
    child_records = []
    proof_losses = {i for i, _, u in root if u == -1}
    for i, _, table in children:
        child = checked(h + str(i))
        require(
            valid(child, table) and values[i] == -max(child.values()),
            "invalid child, use original proposal",
        )
        if any(lo == 1 for _, lo, _ in table):
            proof_losses.add(i)
        child_records.append(dict(action=i, bounds=table, values=child))
    require(
        a in proof_losses
        and b not in proof_losses
        and depth[a] == (-1, -1)
        and depth[b] == (-1, 1),
        "refutation is not a nonloss proof",
    )
    p, q, gain = policies(visits, root)
    diff = sum(values[i] * (q[i] - p.get(i, 0)) for i in values)
    require(
        gain == trans.lower(q, p, root) == 0
        and diff == 0
        and all(q[i] == p.get(i, 0) for i in values),
        "no transport from tied floors",
    )
    return dict(
        history=h,
        request=fingerprint(request),
        before=a,
        after=b,
        values=values,
        depth4=depth,
        delta=values[b] - values[a],
        root=root,
        children=child_records,
        transport_lower=str(gain),
        transport_delta=str(diff),
    )


def audit(exe, raw=None):
    check_cases()
    records = []
    with closing(
        PersistentServerV13(exe, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"})
    ) as s:
        for h, (*_, a, b, visits, modes) in FIXTURES.items():
            sha = check_raw(raw, h) if raw is not None else None
            record = replay(s, h, a, b, visits)
            require(
                set(record["values"].values()) == {-1} and record["delta"] == 0,
                "fixed regression",
            )
            records.append(dict(record, stream=sha, modes=modes))
        # Deliberately losing one-hot input, outside the five observed cases.
        control = replay(s, "2134444133123143243012551050056", 5, 0, ((5, 1.0),))
        require(control["delta"] == 1 and control["values"][0] == 0, "positive control")
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        engine=digest(exe),
        cause=PIN,
        play=old.PIN,
        bitboard=digest(Path(old.__file__)),
        transport=digest(Path(trans.__file__)),
        cases=records,
        synthetic_control=control,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--raw", type=Path, help="Verify the original alpha.2 streams")
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.engine.resolve(strict=True), args.raw),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
