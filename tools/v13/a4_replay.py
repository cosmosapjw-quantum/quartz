"""Reconstruct the preregistered 324-game roster from raw moves and work records."""

from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json
import math
from pathlib import Path

from prototype.gq4 import adapter
from . import (
    a3_audit,
    a3_confirm as flat,
    a4_data as data,
    alpha_play_audit as prior,
    dev_replay as d,
)
from .a4_fault import LegalProbe
from .dev_replay import digest, require, fingerprint

ARMS = ("A3", "CC", "PR", "TR", "STAT", "FAST")
RAW = data.ROOT / "clock/raw"
DOC = data.DOC


def read(path):
    return json.loads(path.read_text())


def schedule(k):
    cells = [(arm, side) for arm in ARMS for side in (1, -1)]
    for rank in range(3):
        rev = (list(d.GAMES).index(k) + rank) % 2
        for arm, side in cells[::-1] if rev else cells:
            yield rank, arm, side


def actor_key(actor):
    return "TR" if actor == "FAST" else actor


def verify_request(t, k, moves, rank, actor):
    seed = 8100000 + list(d.GAMES).index(k) * 10000 + rank * 1000 + len(moves)
    req = d.request(k, moves, d.A, seed, True, "wall")
    if k in flat.SIZE:
        req["gq4"] = "veto"
    require(
        t["actor"] == actor and t["seed"] == seed and t["request"] == fingerprint(req),
        "request",
    )
    require(
        type(t["ns"]) is int and type(t["pre"]) is int and t["ns"] >= t["pre"] >= 0,
        "clock",
    )


def proof(t, k, board, who):
    require(
        t["actor"] == "FAST"
        and t["model"] is None
        and t["response"] is None
        and "work" not in t
        and t["ns"] == t["pre"] >= t["client_ns"] > 0,
        "proof dispatch",
    )
    z = t["exact"]
    require(
        z["cache_hit"] is False
        and z["skipped_search"] is True
        and z["source_nodes"] == z["nodes"] > 0,
        "proof reuse",
    )
    vals = flat.table(k, board, who)
    best = max(vals.values())
    require(
        sorted(z["values"]) == sorted([i, x, x] for i, x in vals.items())
        and z["value"] == best
        and t["action"] == min(i for i in vals if vals[i] == best),
        "exact values",
    )
    return dict(
        exact=1,
        exact_actions=len(vals),
        nodes=z["nodes"],
        ties=int(sum(x == best for x in vals.values()) > 1),
    )


def search(t, k, hist, state, actor, seq, obs, weights, gate):
    r = t["response"]
    require(
        isinstance(r, dict) and r["chosen_idx"] == t["action"] and "exact" not in t,
        "search action",
    )
    key = actor_key(actor)
    require(
        t["seq"] > seq[key] and t["ns"] == prior.elapsed(t) + t["pre"], "serial request"
    )
    seq[key] = t["seq"]
    require(
        r["clock"] == "wall"
        and r["controller_mode"] == d.A
        and r["budget_scope"] == "request"
        and r["budget_us"] == 8000
        and r["budget_reserve_us"] == 1250
        and 0 <= r["search_budget_us"] <= 8000
        and r["request_deadline_miss"] is (r["request_wall_ms"] > 8),
        "budget",
    )
    require(
        r["evaluator_loaded"] is True
        and r["evaluator_kind"] == "gpu_socket_batched"
        and r["evaluator_sha256"] == weights[key]
        and r["weights_digest"] == int(weights[key][:16], 16)
        and (r["observer_kind"], r["observer_sha256"])
        == (("stat", None) if actor == "STAT" else ("plastic_ctm", obs)),
        "weights",
    )
    ruling = prior.ruling(gate, k, hist, r, "veto" if k in flat.SIZE else "raw")
    if not ruling.get("bypass"):
        adapter.ranking(
            r.get("gq4", {}).get("first", t["action"]), state["legal"], r["visit_probs"]
        )
        require(math.isfinite(r["root_value"]), "root")
    return dict(a3_audit.work(t), **ruling, search=1)


def outcome(state, k, n, limit, side, failure):
    final = state["finished"] or (
        k == "gomoku15_omok"
        and n == 224
        and not state["legal"]
        and state["player"] == 1
        and state["outcome_p1"] == 0
    )
    if failure is not None:
        require(
            not final
            and n < limit
            and failure["ply"] == n
            and failure["ns"] > 0
            and failure["error"],
            "failure",
        )
        return "C"
    if not final:
        require(n == limit, "early termination")
        return "C"
    return {1: "W", 0: "D", -1: "L"}[side * state["outcome_p1"]]


def verify_game(g, k, op, order, seq, weights, obs, learn, enc, rules, gate, training):
    rank, arm, side = order
    require(
        (g["lane"], g["opening"], g["rank"], g["model"], g["seat"])
        == (k, op["opening_hash"], rank, arm, side),
        "roster",
    )
    ids, moves = list(op["indices"]), list(op["moves"])
    state = enc.read(k, ids)
    require(
        len(ids) == len(moves) == op["open_plies"]
        and learn.symmetry_orbit_key_v174(k, state)[2] == g["opening"]
        and g["opening"] not in training,
        "opening",
    )
    if k == "chess":
        for i, j in enumerate(ids):
            require(rules.read(k, moves[:i])[j] == moves[i], "opening uci")
    else:
        require(ids == moves, "opening encoding")
    supported = k in flat.SIZE
    if supported:
        board, who = flat.recover(k, moves)
    limit = learn.SELFPLAY_MAX_PLIES[k]
    out = Counter(games=1)
    sides = {"candidate": Counter(), "opponent": Counter()}
    for t in g["turns"]:
        require(
            not state["finished"] and state["legal"] and len(ids) < limit,
            "premature end",
        )
        actor = arm if state["player"] == side else "ref"
        verify_request(t, k, moves, rank, actor)
        a = t["action"]
        require(type(a) is int and a in state["legal"], "legal")
        if supported:
            require(
                board is not None and state["player"] == (1 if who == 1 else -1), "side"
            )
            children = flat.options(k, board, who)
            require(sorted(children) == sorted(state["legal"]), "flat rules")
        if actor == "FAST" and supported and 0 < board.count(0) <= 8:
            metrics = proof(t, k, board, who)
        else:
            metrics = search(t, k, moves, state, actor, seq, obs, weights, gate)
        if supported:
            board, who = children[a], 3 - who
        label = a
        if k == "chess":
            label = rules.read(k, moves)[a]
            require(label == t["response"]["move_str"], "uci")
        overlap = learn.symmetry_orbit_key_v174(k, state)[2] in training
        ids.append(a)
        moves.append(label)
        state = enc.read(k, ids)
        r = t["response"]
        if r is not None:
            require(
                r["next_is_terminal"] == state["finished"]
                and (
                    state["finished"]
                    or state["player"]
                    == (-1 if r["next_player"] == 2 else r["next_player"])
                ),
                "next state",
            )
        metrics.update(
            turns=1,
            late=int(t["ns"] > 8_000_000),
            ns=t["ns"],
            training_orbit=int(overlap),
        )
        out.update(metrics)
        sides["opponent" if actor == "ref" else "candidate"].update(metrics)
    require(g["ids"] == ids and g["moves"] == moves, "trajectory")
    fail = g["failure"]
    if fail is not None:
        actor = arm if state["player"] == side else "ref"
        require(actor == fail["actor"], "failed actor")
        seq.pop(actor_key(actor), None)
        out.update(
            errors=1, failed_ns=fail["ns"], failed_late=int(fail["ns"] > 8000000)
        )
    result = outcome(state, k, len(ids), limit, side, fail)
    require(g["result"] == result, "outcome")
    if supported and result != "C":
        require(
            (board is None or not flat.options(k, board, who))
            and flat.solve(k, board, who) * (1 if who == 1 else -1)
            == state["outcome_p1"],
            "flat terminal",
        )
        out.update(flat_final=1)
    out[result] += 1
    return out, sides


def run():
    from . import dev_learning as learn, alpha_play_plan as ap

    cfg = read(DOC / "DATA.json")
    require(
        digest(DOC / "opens.json") == cfg["opens"]
        and digest(DOC / "rows.json") == cfg["panel"],
        "panel",
    )
    panel = read(DOC / "opens.json")["clock"]
    require(
        set(panel) == set(d.GAMES)
        and digest(d.BIN) == d.BINARY
        and digest(prior.GATE)
        == "66df71a4e94faf23cda9b9a78151a27586fa3b96a668277cbbd8ade8c20e0c83",
        "rules",
    )
    old = read(data.prev.DOC / "DELIVERY.json")
    weights = dict(ref=old["models"]["OO"], A3=old["models"]["TR"])
    for fit in read(DOC / "MODEL.json")["fits"]:
        if fit["seed"] == 4109201:
            weights[fit["treatment"]] = fit["checkpoint"]
    weights["STAT"] = weights["TR"]
    observed = d.load_assets()["observers"]
    tr, _, _ = ap.training()
    orbits = {k: {learn.symmetry_orbit_key_v174(k, x)[2] for x in tr[k]} for k in panel}
    for folder in (DOC, data.prev.DOC):
        for row in read(folder / "rows.json"):
            if row["role"] == "train":
                orbits[row["lane"]].add(row["orbit"])
    contract = None
    total = Counter()
    costs = defaultdict(lambda: defaultdict(Counter))
    lanes = {}
    raw = {}
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        LegalProbe(d.BIN) as rules,
        adapter.Gate(prior.GATE) as gate,
    ):
        for k in d.GAMES:
            meta = RAW / (k + ".json")
            file = RAW / (k + ".gz")
            m = read(meta)
            ops = panel[k]
            require(
                len(ops) == len({z["opening_hash"] for z in ops}) == 3,
                "distinct openings",
            )
            if contract is None:
                c = m["contract"]
                require("NVIDIA" in c["device"], "device")
                contract = dict(
                    **d.DEV,
                    source=digest(Path(__file__).with_name("a4_clock.py")),
                    cost=digest(Path(__file__).with_name("a4_cost.py")),
                    engine=old["engine"],
                    solver=old["solver"],
                    protocol=digest(DOC / "PROTOCOL.md"),
                    ops=fingerprint(panel),
                    weights=weights,
                    device=c["device"],
                    torch=c["torch"],
                )
            obs = observed[f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"]
            require(
                not meta.is_symlink()
                and not file.is_symlink()
                and m["contract"] == contract
                and m["observer"] == obs
                and m["raw"] == digest(file)
                and m["peak"] > 0,
                "binding",
            )
            raw[k] = dict(metadata=digest(meta), stream=m["raw"])
            seq = Counter()
            counts = Counter()
            table = []
            with gzip.open(file, "rt") as f:
                for g, order in zip(map(json.loads, f), schedule(k), strict=True):
                    rank, arm, side = order
                    row, sides = verify_game(
                        g,
                        k,
                        ops[rank],
                        order,
                        seq,
                        weights,
                        obs,
                        learn,
                        enc,
                        rules,
                        gate,
                        orbits[k],
                    )
                    counts.update(row)
                    for who, count in sides.items():
                        costs[arm][who].update(count)
                    table.append([rank, arm, side, g["result"], len(g["turns"])])
            require(m["results"] == table, "runner summary")
            lanes[k] = counts
            total.update(counts)
            print(
                k,
                counts["games"],
                counts["turns"],
                counts["late"],
                counts["errors"],
                counts["exact"],
                flush=True,
            )
    require(
        total["games"] == 324 and total["turns"] == total["search"] + total["exact"],
        "panel count",
    )
    report = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        contract=contract,
        rules=d.BINARY,
        flat=digest(Path(flat.__file__)),
        gate=digest(prior.GATE),
        raw=raw,
        lanes=lanes,
        totals=total,
        by_arm=costs,
    )
    (data.ROOT / "replay/REPLAY.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(dict(total))


if __name__ == "__main__":
    run()
