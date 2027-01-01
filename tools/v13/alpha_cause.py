"""Matched first divergence and fixed-proposal proof replay. No timing intervention."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from itertools import product
from prototype.gq4 import adapter
from . import alpha_play as run, alpha_play_plan as p, dev_replay as d
from .dev_replay import require, digest

ROOT = p.ROOT.parent / "cause"
PLAY = p.DOC / "PLAY.json"
PIN = "33c687841c3c542fb40f2259c60faa30dbb4ee399cd34b11b32f2624e5883459"
GATE = d.OUT / "proto01/speed/proto_gate"
C4 = "gravity_connect4"
SCORE = {"W": 1, "D": 0.5, "L": 0}


def gravity(moves, action, depth):
    """Independent column lists. Zero combines unresolved and draw."""
    board = [[] for _ in range(7)]

    def drop(x, who):
        require(type(x) is int and 0 <= x < 7 and len(board[x]) < 6, "column")
        y = len(board[x])
        board[x].append(who)
        for u, v in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for side in (1, -1):
                a, b = x + side * u, y + side * v
                while 0 <= a < 7 and 0 <= b < len(board[a]) and board[a][b] == who:
                    count += 1
                    a, b = a + side * u, b + side * v
            if count >= 4:
                return True
        return False

    def after(x, who, plies):
        win = drop(x, who)
        try:
            if win:
                return 1
            if plies == 1:
                return 0
            best = -1
            any_move = False
            for i, col in enumerate(board):
                if len(col) == 6:
                    continue
                any_move = True
                best = max(best, after(i, -who, plies - 1))
                if best == 1:
                    break
            return -best if any_move else 0
        finally:
            board[x].pop()

    require(depth in range(1, 5), "depth")
    for j, x in enumerate(moves):
        require(not drop(x, (-1) ** j), "terminal prefix")
    return after(action, (-1) ** len(moves), depth)


def exact4(moves, action):
    """Exact gravity negamax. One sentinel per column prevents wraparound."""
    from functools import lru_cache

    require(23 <= len(moves) < 42, "endgame only")
    mask = sum(63 << (7 * i) for i in range(7))
    bottom = sum(1 << (7 * i) for i in range(7))

    def won(x):
        for stride in (1, 6, 7, 8):
            twos = x & (x >> stride)
            if twos & (twos >> (2 * stride)):
                return True
        return False

    def legal(me, other):
        return ((me | other) + bottom) & mask

    @lru_cache(maxsize=262144)
    def score(me, other):
        if won(other):
            return -1
        free = legal(me, other)
        if not free:
            return 0
        # One win ends play; two opponent wins cannot both be stopped.
        forced = 0
        bits = free
        while bits:
            bit = bits & -bits
            bits ^= bit
            if won(me | bit):
                return 1
            if won(other | bit):
                forced |= bit
        if forced.bit_count() > 1:
            return -1
        bits = forced or free
        best = -1
        while bits:
            bit = bits & -bits
            bits ^= bit
            best = max(best, -score(other, me | bit))
            if best == 1:
                break
        return best

    me = other = 0
    for x in [*moves, action]:
        require(type(x) is int and 0 <= x < 7 and not won(other), "prefix")
        bit = legal(me, other) & (63 << (7 * x))
        require(bit and not bit & (bit - 1), "illegal gravity")
        me, other = other, me | bit
    ans = -score(me, other)
    n = score.cache_info().misses
    score.cache_clear()
    return ans, n


def origin(a, b, new, actor):
    require(a != new, "no divergence")
    if actor == "ref":
        require(b == new, "opponent changed")
        return "opponent"
    if a == b:
        return "veto"
    return "proposal" if b == new else "mixed"


def values(moves, a):
    return [gravity(moves, a, h) for h in (2, 4)]


def analyze(gate, k, seq, game):
    mode = game["mode"]
    history = list(seq)
    c = Counter()
    flips = {}
    for row in game["turns"]:
        q = row["response"]
        if row["actor"] != "ref":
            z = q["gq4"]
            require(mode == z["mode"] and row["ply"] == len(history), "binding")

            def search():
                return z["first"], q["visit_probs"]

            base = gate.choose(k, history, search, veto=False)
            new = gate.choose(k, history, search, veto=True)
            require(
                base.proof["bounds"] == new.proof["bounds"]
                and base.action == z["first"]
                and base.skipped == new.skipped == z["skipped"]
                and q["chosen_idx"] == (new if mode == "veto" else base).action,
                "replay",
            )
            c["turns"] += 1
            c["skipped"] += base.skipped
            c["probes"] += len(new.probes)
            if new.action != base.action:
                a, b = base.action, new.action
                bounds = {u: (lo, h) for u, lo, h in base.proof["bounds"]}
                denied = {
                    u
                    for u, n, child in new.probes
                    if any(lo == 1 for _, lo, _ in child)
                }
                require(
                    (bounds[a][1] == -1 or a in denied)
                    and b not in denied
                    and bounds[b][1] != -1,
                    "loss proof",
                )
                change = dict(
                    before=a,
                    after=b,
                    before_known=bounds[a][1] == -1,
                    after_nonloss=bounds[b][0] >= 0,
                )
                if k == C4:
                    x, y = values(history, a), values(history, b)
                    require(x[1] == -1 and y[1] >= 0, "independent gravity")
                    change.update(before_depths=x, after_depths=y)
                    c["immediate"] += x[0] == -1
                    u, nu = exact4(history, a)
                    v, nv = exact4(history, b)
                    require(u == -1 and v >= u, "endgame")
                    all_values = {str(i): exact4(history, i)[0] for i in bounds}
                    require(
                        all_values[str(a)] == u and all_values[str(b)] == v,
                        "same state",
                    )
                    change.update(
                        exact=[u, v],
                        searched=[nu, nv],
                        history=list(history),
                        all_values=all_values,
                    )
                    c["strict_gain"] += int(v > u)
                    c["still_lost"] += int(v == -1)
                flips[len(history)] = change
                c["changed"] += 1
                c["root_known"] += change["before_known"]
                c["safe_proven"] += change["after_nonloss"]
        history.append(q["chosen_idx"])
    require(history == game["moves"], "history")
    if k == C4:
        require(
            all(z["history"] == history[:i] for i, z in flips.items()),
            "immutable prefix",
        )
    return c, flips


def divergence(k, seq, lhs, rhs):
    require(lhs["mode"] == "proof" and rhs["mode"] == "veto", "arms")
    for x, y in zip(lhs["turns"], rhs["turns"]):
        a, b = x["response"], y["response"]
        if a["chosen_idx"] == b["chosen_idx"]:
            continue
        assert_actor = x["actor"]
        require(
            assert_actor == y["actor"]
            and x["seed"] == y["seed"]
            and x["ply"] == y["ply"]
            and not (a["gq4"]["skipped"] or b["gq4"]["skipped"]),
            "matched prefix",
        )
        before = a["chosen_idx"]
        first = b["gq4"]["first"]
        final = b["chosen_idx"]
        require(before == a["gq4"]["first"], "proof")
        r = dict(
            kind=origin(before, first, final, assert_actor),
            actor=assert_actor,
            ply=x["ply"],
            before=before,
            first=first,
            final=final,
            same_visits=a["visit_probs"] == b["visit_probs"],
            sims=[a["sims_total"], b["sims_total"]],
            ns=[x["e2e_ns"], y["e2e_ns"]],
        )
        if k == C4:
            h = lhs["moves"][: x["ply"]]
            require(h == rhs["moves"][: x["ply"]] and h[: len(seq)] == seq, "history")
            r.update(
                history=h,
                before_depths=values(h, before),
                first_depths=values(h, first),
                final_depths=values(h, final),
            )
        return r
    require(
        lhs["moves"] == rhs["moves"] and lhs["result"] == rhs["result"],
        "unmatched length",
    )
    return dict(kind="same")


def main():
    require(digest(PLAY) == PIN and digest(p.PLAN) == run.PIN, "play pin")
    report = p.read(PLAY)
    require(
        digest(GATE) == report["gate"]
        and digest(Path(adapter.__file__)) == report["adapter"],
        "alpha1",
    )
    ops = p.read(p.PLAN)["ops"]
    summaries = {}
    records = []
    observed = 0
    with adapter.Gate(GATE) as gate:
        for k, m in product(p.NATIVE, p.MODELS):
            counts = {u: Counter() for u in ("proof", "veto")}
            kinds = defaultdict(Counter)
            for s, j in product(p.SEEDS, range(3)):
                prefix = run.stem(s, k, j)
                raw = prefix.with_suffix(".jsonl.gz")
                require(digest(raw) == report["raw"][prefix.name]["stream"], "raw")
                with gzip.open(raw, "rt") as stream:
                    paired = {
                        (g["mode"], g["seat"]): g
                        for g in map(json.loads, stream)
                        if g["model"] == m
                    }
                h = ops[k][j]["moves"]
                for seat in (1, -1):
                    lhs, rhs = [paired[u, seat] for u in ("proof", "veto")]
                    detail = {}
                    for row in (lhs, rhs):
                        require(
                            (row["seed"], row["lane"], row["rank"], row["seat"])
                            == (s, k, j, seat),
                            "key",
                        )
                        c, edits = analyze(gate, k, h, row)
                        counts[row["mode"]].update(c)
                        detail[row["mode"]] = {str(i): rec for i, rec in edits.items()}
                    info = divergence(k, h, lhs, rhs)
                    change = SCORE[rhs["result"]] - SCORE[lhs["result"]]
                    acc = kinds[info["kind"]]
                    acc["n"] += 1
                    acc["delta"] += change
                    acc["gain" if change > 0 else "loss" if change < 0 else "flat"] += 1
                    if info["kind"] != "same":
                        acc["unequal_sims"] += int(info["sims"][0] != info["sims"][1])
                        acc["late"] += int(max(info["ns"]) > 8000000)
                    records.append(
                        dict(
                            lane=k,
                            model=m,
                            seed=s,
                            rank=j,
                            seat=seat,
                            edits=detail,
                            split=info,
                            score_delta=change,
                        )
                    )
            observed += counts["veto"]["changed"]
            require(sum(x["n"] for x in kinds.values()) == 18, "size")
            value = report["summary"]["lanes"][k]
            delta = value["veto"][m]["macro"][0] - value["proof"][m]["macro"][0]
            require(
                abs(sum(x["delta"] for x in kinds.values()) / 18 - delta) < 1e-12,
                "score",
            )
            summaries.setdefault(k, {})[m] = dict(
                same_input=counts, first=dict(kinds), delta=delta
            )
            print(
                k,
                m,
                counts["proof"]["changed"],
                counts["veto"]["changed"],
                {u: (v["n"], v["delta"]) for u, v in kinds.items()},
                flush=True,
            )
    require(observed == report["cost"]["changed"] and len(records) == 270, "totals")
    obj = dict(
        **d.DEV,
        play=PIN,
        plan=run.PIN,
        gate=report["gate"],
        source=digest(Path(__file__)),
        pairs=len(records),
        observed=observed,
        lanes=summaries,
        records=records,
    )
    dest = ROOT / "CAUSE.json"
    if not dest.exists():
        with dest.open("x") as f:
            f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
    require(p.read(dest) == obj, "recount")
    print(digest(dest))


if __name__ == "__main__":
    main()
