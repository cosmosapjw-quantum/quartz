"""Independent geometry, bills and opening-block resampling for K04."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
from . import (
    joint_arena_audit as a,
    joint_veto as v,
    joint_replica_audit as stats,
    proto_arena as runner,
)
from .dev_replay import require, digest, DEV
from .joint_arena_audit import ALL, first, LINES, bill, bounds


def verified_work(p, b, n):
    require(
        type(p["nodes"]) is int
        and p["nodes"] == (len(b) + 1 if len(b) > 3 else n)
        and p["ns"] > 0,
        "proof work",
    )


def probe(own, opp, r):
    probes = r["probes"]
    legal = a.ALL - own - opp
    rank = dict(r["visits"])
    first = r["proposed"]
    require(
        len(rank) == len(r["visits"])
        and set(rank) <= legal
        and first in legal
        and all(0 <= x <= 1 for x in rank.values())
        and abs(sum(rank.values()) - 1) < 1e-5,
        "policy",
    )
    moves = [first] + sorted(legal - {first}, key=lambda i: (-rank.get(i, 0), i))
    require(
        probes
        and len(probes) <= len(moves)
        and sum(r["batches"]) == r["rows"]
        and all(x > 0 for x in r["batches"]),
        "probes",
    )
    nodes = ns = examined = 0
    for i, p in enumerate(probes):
        require(p["a"] == moves[i], "ordering")
        b, n = a.bounds(opp, own | {p["a"]})
        lost = max(lo for _, lo, hi in b) == 1
        require(
            p["table"] == b
            and p["nodes"] > 0
            and lost == p["lost"]
            and (lost or i == len(probes) - 1),
            "proof",
        )
        verified_work(p, b, n)
        nodes += p["nodes"]
        ns += p["ns"]
        examined += len(b)
    require(not lost or len(probes) == len(moves), "premature")
    require(
        r["best"] == (first if lost else probes[-1]["a"])
        and 0 < ns <= r["extra_ns"] <= r["elapsed"] - r["cert"]["elapsed"],
        "selection",
    )
    return Counter(
        candidates=1,
        probes=len(probes),
        root_refuted=int(probes[0]["lost"]),
        all_refuted=int(lost),
        changed=int(r["best"] != first),
        extra_nodes=nodes,
        extra_ns=r["extra_ns"],
        extra_bounds=examined,
    )


def replay(op, g):
    rank, x, y, black = g["key"]
    root = op["moves"]
    own, opp = set(root[::2]), set(root[1::2])
    require(g["opening"] == op["opening_id"] and g["moves"], "opening")
    score = 0.5
    for i, r in enumerate(g["moves"]):
        a = r["best"]
        isx = black == (i % 2 == 0)
        require(
            r["arm"] == (x if isx else y)
            and r["side"] == ("X" if isx else "Y")
            and r["seed"] == 5801004 + 100 * rank + i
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
                and cert["nodes"] > 0
                and 0 < cert["ns"] <= cert["elapsed"] <= r["elapsed"],
                "bounds",
            )
            verified_work(cert, b, n)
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


def audit():
    from scripts.p2 import p2bench as p

    path = runner.ROOT / "measured"
    frozen = json.loads((runner.ROOT / "frozen.json").read_text())
    plan = json.loads((runner.ROOT / "plan.json").read_text())
    require(
        frozen["source"] == digest(Path(runner.__file__))
        and frozen["gate"] == digest(runner.PROOF)
        and frozen["plan"]
        == digest(runner.ROOT / "plan.json")
        == "23cfeb8d3849f44dbccf979f4bcf290c1be6396859b3fe26d3480152eb749f3d",
        "freeze",
    )
    require(plan == runner.design(), "orbit exclusions")
    ops = plan["openings"]
    bank = {
        o["opening_id"]: o["moves"] for o in p.opening_bank() if o["split"] == "dev"
    }
    require(
        len(ops)
        == len({p.canonical(o["moves"][::2], o["moves"][1::2]) for o in ops})
        == len({o["parent"] for o in ops})
        == runner.N
        and all(o["moves"][:2] == bank[o["parent"]] for o in ops),
        "D4",
    )
    info = json.loads((path / "id.json").read_text())
    require(
        info["protocol"] == runner.PROTOCOL == digest(runner.ROOT / "protocol.txt")
        and info["source"] == digest(Path(v.__file__))
        and info["backend"] == digest(Path(v.j.__file__))
        and info["anchor"] == v.A1
        and info["weights"] == v.c.MODEL
        and info["model"] == "EXIT1"
        and info["anchor_binary"] == v.c.BINARY
        and info["gate"] == frozen["gate"]
        and info["binary"] == v.d.BINARY == digest(v.d.BIN)
        and info["device"] == "cpu-fp32"
        and info["runner"] == digest(Path(p.__file__))
        and info["openings"] == ops
        and not info["pilot"]
        and info["observer"]
        == v.d.load_assets()["observers"]["obs_lofgo_no_gomoku_plastic_ctm.bin"],
        "provenance",
    )
    games = list(map(json.loads, (path / "games.jsonl").read_text().splitlines()))
    require(
        list(map(lambda g: tuple(g["key"]), games)) == runner.schedule(), "coverage"
    )
    extra = Counter()
    groups = {"GQ": [], "GQ4": []}
    for g in games:
        i, x, y, seat = g["key"]
        op = ops[i]
        replay(op, g)
        groups[x].append(g)
        own, opp = set(op["moves"][::2]), set(op["moves"][1::2])
        for r in g["moves"]:
            use = r["arm"] == "GQ4" and not r["skipped"]
            require(("probes" in r) == use, "precheck")
            if use:
                extra.update(probe(own, opp, r))
            own.add(r["best"])
            own, opp = opp, own
    require(
        extra["root_refuted"] == extra["all_refuted"] + extra["changed"], "decision"
    )
    with patch.object(stats, "replica", runner):
        results = {k: stats.measure(group) for k, group in groups.items()}
        paired = stats.paired(groups)
    for k, result in results.items():
        m = result["X"]
        m["nodes_with_veto"] = m["proof_nodes"] + (
            extra["extra_nodes"] if k == "GQ4" else 0
        )
        m["proof_ns_with_veto"] = m["proof_ns"] + (
            extra["extra_ns"] if k == "GQ4" else 0
        )
        m["ms_per_move"] = m["elapsed_ns"] / 1e6 / m["moves"]
        m["proof_ms_per_move"] = m["proof_ns_with_veto"] / 1e6 / m["moves"]
    return dict(
        **DEV,
        audit=digest(Path(__file__)),
        runner=digest(Path(runner.__file__)),
        statistics=digest(Path(stats.__file__)),
        frozen=frozen,
        auditor=digest(Path(a.__file__)),
        id=digest(path / "id.json"),
        raw=digest(path / "games.jsonl"),
        info=info,
        results=results,
        paired=paired,
        veto=extra,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
