"""Check every root and opponent certificate and summarize the additional work."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
from . import joint_arena_audit as a, joint_veto as v
from .dev_replay import require, digest, DEV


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
            and p["nodes"] == n
            and lost == p["lost"]
            and (lost or i == len(probes) - 1),
            "proof",
        )
        nodes += n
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


def paired(groups):
    def by_seat(g):
        return {(x["key"][0], x["key"][-1]): x["score"] for x in g}

    x, y = map(by_seat, (groups["GQ4"], groups["GQ"]))
    require(x.keys() == y.keys() and len(x) == 48, "matched seats")
    deltas = np.array([[x[i, b] - y[i, b] for b in (True, False)] for i in range(24)])
    ids = np.random.default_rng(701051).integers(24, size=(10000, 24))
    diff = deltas.mean(1)[ids].mean(1)
    return dict(
        score_gain=float(deltas.mean()),
        paired_bounds=np.quantile(diff, [0.025, 0.975]).tolist(),
        better=int((deltas > 0).sum()),
        worse=int((deltas < 0).sum()),
        ties=int((deltas == 0).sum()),
        per_opening=deltas.mean(1).tolist(),
    )


def audit():
    from scripts.p2 import p2bench as p

    path = v.ROOT / "measured"
    ops = v.openings()
    info = json.loads((path / "id.json").read_text())
    require(
        info["protocol"] == v.PROTOCOL == digest(v.ROOT / "protocol.txt")
        and info["source"] == digest(Path(v.__file__))
        and info["backend"] == digest(Path(v.j.__file__))
        and info["anchor"] == v.A1
        and info["weights"] == v.c.MODEL
        and info["model"] == "EXIT1"
        and info["anchor_binary"] == v.c.BINARY
        and info["gate"] == v.GATE == digest(v.PROOF)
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
    require(list(map(lambda g: tuple(g["key"]), games)) == v.schedule(), "coverage")
    extra = Counter()
    groups = {"GQ": [], "GQ4": []}
    for g in games:
        i, x, y, seat = g["key"]
        op = ops[i]
        a.replay(op, dict(g, key=[i + 24, x, y, seat]))
        groups[x].append(g)
        own, opp = ({u} for u in op["moves"])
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
    results = {k: a.measure(group) for k, group in groups.items()}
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
        auditor=digest(Path(a.__file__)),
        id=digest(path / "id.json"),
        raw=digest(path / "games.jsonl"),
        info=info,
        results=results,
        paired=paired(groups),
        veto=extra,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
