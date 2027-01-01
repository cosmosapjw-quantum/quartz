"""Independent J05 replay using coordinate geometry and paired-opening resampling."""

from collections import Counter
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from . import joint_arena as j
from .future_cost_audit import LINES, wins
from .dev_replay import DEV, digest, require

ALL = frozenset(range(49))


def first(b):
    max_upper = max(r[2] for r in b)
    n = sum(r[2] == max_upper for r in b)
    for a, lo, h in b:
        if lo == max_upper or (
            h == max_upper
            and n == 1
            and lo >= max((r[2] for r in b if r[0] != a), default=-1)
        ):
            return a
    return None


def small(x, y):
    if any(t <= y for t in LINES):
        return -1, 1
    left = ALL - x - y
    if not left:
        return 0, 1
    sub = [small(y, x | {a}) for a in left]
    return -min(v for v, n in sub), 1 + sum(n for v, n in sub)


@lru_cache(maxsize=4096)
def exact(x, y):
    empty = ALL - x - y
    res = []
    count = 1
    mine, theirs = wins(x, y), wins(y, x)
    n = len(empty)
    for a in sorted(empty):
        if n <= 3:
            v, nodes = small(y, x | {a})
            lo = hi = -v
            count += nodes
        elif a in mine:
            lo = hi = 1
            count += 1
        else:
            replies = len(theirs - {a})
            count += n + (n - 1 - replies) * (n - 2)
            if replies:
                lo = hi = -1
            elif len(wins(x | {a}, y)) >= 2:
                lo = hi = 1
            else:
                lo, hi = -1, 1
        res.append([a, lo, hi])
    return res, count


def bounds(x, y):
    return exact(frozenset(x), frozenset(y))


def bill(r, done):
    require(
        0 <= r["nb"] <= r["rows"] == r["ec"] <= r["slots"] and r["elapsed"] > 0, "bill"
    )
    if r["skipped"] or r.get("native_stop"):
        require(r["it"] == r["slots"] == 0 and (r["skipped"] or done), "zero")
    else:
        require(
            0 < r["it"] <= (67 if r["arm"].endswith("A1") else 64) and r["nb"] > 0,
            "budget",
        )
    if r["arm"].endswith("Q") and not r["skipped"]:
        require(
            sum(r["batches"]) == r["rows"] and all(v > 0 for v in r["batches"]), "batch"
        )


def replay(op, g):
    rank, x, y, black = g["key"]
    a, b = op["moves"]
    own, opp = {a}, {b}
    require(g["opening"] == op["opening_id"] and g["moves"], "opening")
    score = 0.5
    for i, r in enumerate(g["moves"]):
        a = r["best"]
        isx = black == (i % 2 == 0)
        require(
            r["arm"] == (x if isx else y)
            and r["side"] == ("X" if isx else "Y")
            and r["seed"] == 5701002 + 100 * rank + i
            and a in ALL - own - opp,
            "side",
        )
        cert = r["cert"]
        require((cert is not None) == r["arm"].startswith("G"), "proof arm")
        choice = None
        if cert is not None:
            b, n = bounds(own, opp)
            require(
                b == cert["bounds"]
                and n == cert["nodes"]
                and 0 < cert["ns"] <= cert["elapsed"] <= r["elapsed"],
                "bounds",
            )
            choice = first(b)
        require(
            r["skipped"] == (choice is not None) and (choice is None or choice == a),
            "choice",
        )
        own.add(a)
        win = any(w <= own for w in LINES)
        done = win or len(own) + len(opp) == 49
        require(done == (i == len(g["moves"]) - 1), "end")
        bill(r, done)
        if win:
            score = float(isx)
        if "next_done" in r:
            require(
                r["next_done"] == done
                and r["next_win"] == ((1 if i % 2 == 0 else -1) if win else 0),
                "endpoint",
            )
        own, opp = opp, own
    require(g["score"] == score, "result")


def measure(games):
    data = []
    for i in range(24):
        pair = [g for g in games if g["key"][0] == i]
        require(
            len(pair) == 2 and {g["key"][-1] for g in pair} == {True, False}, "pair"
        )
        values = [sum(g["score"] for g in pair) / 2]
        for tag in ("X", "Y"):
            rows = [r["rows"] for g in pair for r in g["moves"] if r["side"] == tag]
            values.extend([sum(rows), len(rows)])
        data.append(values)
    points = np.asarray(data)
    draw = np.random.default_rng(701051).integers(24, size=(10000, 24))
    score, r1, n1, r2, n2 = points[draw].mean(1).T
    require(np.all(r2 > 0) and np.all(n1 > 0), "denominators")
    low = float(np.quantile(score, 0.05))
    high = float(np.quantile(r1 * n2 / (n1 * r2), 0.95))
    stats = {}
    for tag in ("X", "Y"):
        moves = [r for g in games for r in g["moves"] if r["side"] == tag]
        t = Counter()
        for r in moves:
            cert = r["cert"]
            t.update(
                moves=1,
                sims=r["it"],
                evaluated_rows=r["rows"],
                slots=r["slots"],
                physical_batches=r["nb"],
                proof_nodes=cert["nodes"] if cert else 0,
                proof_ns=cert["elapsed"] if cert else 0,
                elapsed_ns=r["elapsed"],
                skipped=int(r["skipped"]),
                forced_loss=int(
                    cert is not None and max(v[2] for v in cert["bounds"]) == -1
                ),
                native_stop=int(r.get("native_stop", False)),
                examined=len(cert["bounds"]) if cert else 0,
            )
        stats[tag] = dict(
            **t,
            rows_per_move=t["evaluated_rows"] / t["moves"],
            batches_per_move=t["physical_batches"] / t["moves"],
            sims_per_move=t["sims"] / t["moves"],
            paid_moves=t["moves"] - t["skipped"] - t["native_stop"],
            sims_per_paid=t["sims"] / (t["moves"] - t["skipped"] - t["native_stop"]),
            rows_per_paid=t["evaluated_rows"]
            / (t["moves"] - t["skipped"] - t["native_stop"]),
        )
    return dict(
        games=len(games),
        wdl=[sum(g["score"] == v for g in games) for v in (1, 0.5, 0)],
        score=float(points[:, 0].mean()),
        score_lower=low,
        ratio=stats["X"]["rows_per_move"] / stats["Y"]["rows_per_move"],
        ratio_upper=high,
        original_resampling=legacy(points),
        screen_only=bool(low > 0.45 and high <= 0.7),
        **stats,
    )


def fixed_replay(games, ops):
    """Post hoc. Apply the certificate to Q's logged roots. Do not change the trajectory."""
    total = Counter()
    for game in games:
        i = game["key"][0]
        a, b = ops[i]["moves"]
        own, other = {a}, {b}
        for r in game["moves"]:
            if r["arm"] == "Q":
                table, _ = bounds(own, other)
                chosen = first(table)
                paid = r["rows"]
                forced = all(h == -1 for _, _, h in table)
                total.update(
                    n=1,
                    actual=paid,
                    save=paid if chosen is not None else 0,
                    save_forced=paid if forced else 0,
                    already_free=int(paid == 0),
                    same_action_save=paid if chosen == r["best"] else 0,
                    changed=int(chosen is not None and chosen != r["best"]),
                )
            own.add(r["best"])
            own, other = other, own
    return total


def divergence(games):
    """Identify the first different action on a common history and seed."""
    result = Counter()
    for i in range(24):
        a, b = (g for g in games if g["key"][0] == i)
        delta = next(
            ((x, y) for x, y in zip(a["moves"], b["moves"]) if x["best"] != y["best"]),
            None,
        )
        if delta is None:
            require(
                len(a["moves"]) == len(b["moves"]) and a["score"] + b["score"] == 1,
                "same line",
            )
            result["identical"] += 1
            continue
        x, y = delta
        require(
            x["seed"] == y["seed"] and {x["arm"], y["arm"]} == {"GQ", "Q"}, "prefix"
        )
        cand = x if x["arm"] == "GQ" else y
        result["certificate" if cand["skipped"] else "unexplained"] += 1
    return result


def exposed(own, opp, a):
    # Whether the opponent has an exact win within three more plies.
    if a in wins(own, opp):
        return False
    return any(lo == 1 for b, lo, h in bounds(opp, own | {a})[0])


def diagnose(games, ops):
    """First handover of a forced win with an alternative that avoids this proof."""
    counters = Counter()
    cases = []
    for g in games:
        i, x, y, black = g["key"]
        a, b = ops[i]["moves"]
        own, opp = {a}, {b}
        first_seen = set()
        for ply, r in enumerate(g["moves"], 2):
            action = r["best"]
            tag = r["side"]
            if tag not in first_seen and exposed(own, opp, action):
                first_seen.add(tag)
                other = next(
                    (
                        a
                        for a in sorted(ALL - own - opp - {action})
                        if not exposed(own, opp, a)
                    ),
                    None,
                )
                if other is not None:
                    label = (
                        "already_3"
                        if dict((a, hi) for a, lo, hi in bounds(own, opp)[0])[action]
                        == -1
                        else "next_4"
                    )
                    lost = g["score"] == (0 if tag == "X" else 1)
                    counters[tag + "_" + label] += 1
                    counters[tag + "_loss"] += int(lost)
                    cases.append([i, black, tag, ply, action, other, label, lost])
                else:
                    counters[tag + "_all_exposed"] += 1
            own.add(action)
            own, opp = opp, own
    return dict(first=dict(counters), cases=cases)


def legacy(points):
    from scripts.p2 import p2analyze

    clusters = dict(enumerate(points.tolist()))
    lower = p2analyze.boot(clusters, lambda rows: sum(x[0] for x in rows) / len(rows))[
        -1
    ]

    def ratio(rows):
        _, rx, nx, ry, ny = map(sum, zip(*rows))
        return rx * ny / (ry * nx)

    upper = p2analyze.boot_quantile(clusters, ratio, 0.95)
    return dict(score_lower=lower, ratio_upper=upper)


def audit():
    from scripts.p2 import p2bench as p

    inv = j.d.load_assets()
    ops = j.openings()
    require(
        digest(j.ROOT / "protocol.txt") == j.PROTOCOL
        and digest(j.PROOF) == j.GATE
        and digest(j.d.BIN) == j.d.BINARY,
        "frozen",
    )
    out = dict(
        **DEV,
        source=digest(Path(j.__file__)),
        audit=digest(Path(__file__)),
        protocol=j.PROTOCOL,
        proof=j.GATE,
        reader_binary=j.d.BINARY,
        anchor=j.A1,
        anchor_binary=j.c.BINARY,
        openings=[o["opening_id"] for o in ops],
        results={},
    )
    for name in j.MODELS:
        path = j.ROOT / name
        info = json.loads((path / "id.json").read_text())
        games = list(map(json.loads, (path / "games.jsonl").read_text().splitlines()))
        exit1 = name == "EXIT1"
        weight = j.c.MODEL if exit1 else inv["models"][j.d.MODELS[name]]
        require(
            info["source"] == out["source"]
            and info["model"] == name
            and info["weights"] == weight
            and info["binary"] == j.d.BINARY
            and info["anchor"] == (j.A1 if exit1 else None)
            and info["anchor_binary"] == (j.c.BINARY if exit1 else None)
            and info["runner"] == digest(Path(p.__file__))
            and info["observer"]
            == inv["observers"]["obs_lofgo_no_gomoku_plastic_ctm.bin"]
            and info["openings"] == ops
            and info["gate"] == j.GATE
            and info["protocol"] == j.PROTOCOL
            and not info["pilot"]
            and info["device"] == "cpu-fp32",
            "provenance",
        )
        require([tuple(g["key"]) for g in games] == j.schedule(name), "schedule")
        groups = {}
        for g in games:
            rank, x, y, seat = g["key"]
            replay(ops[rank], g)
            groups.setdefault(f"{x}-{y}", []).append(g)
        out["results"][name] = dict(
            id=digest(path / "id.json"),
            raw=digest(path / "games.jsonl"),
            weights=weight,
            observer=info["observer"],
            contrasts={k: measure(group) for k, group in groups.items()},
            fixed_replay={
                k: fixed_replay(group, ops)
                for k, group in groups.items()
                if "Q" in k.split("-")
            },
            first_divergence=divergence(groups["GQ-Q"]),
            handover={k: diagnose(group, ops) for k, group in groups.items()},
        )
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
