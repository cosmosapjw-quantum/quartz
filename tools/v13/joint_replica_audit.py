"""Check every root and opponent certificate and summarize the additional work."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
from . import joint_arena_audit as a, joint_veto as v
from .dev_replay import require, digest, DEV


from . import joint_replica as replica
from .joint_veto_audit import probe
from .joint_arena_audit import legacy


def measure(games):
    data = []
    for i in range(replica.N):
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
    draw = np.random.default_rng(701051).integers(replica.N, size=(10000, replica.N))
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


def paired(groups):
    def by_seat(g):
        return {(x["key"][0], x["key"][-1]): x["score"] for x in g}

    x, y = map(by_seat, (groups["GQ4"], groups["GQ"]))
    require(x.keys() == y.keys() and len(x) == 2 * replica.N, "matched seats")
    deltas = np.array(
        [[x[i, b] - y[i, b] for b in (True, False)] for i in range(replica.N)]
    )
    ids = np.random.default_rng(701051).integers(replica.N, size=(10000, replica.N))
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

    path = replica.ROOT / "measured"
    require(
        (replica.ROOT / "runner.sha").read_text().strip()
        == digest(Path(replica.__file__)),
        "runner",
    )
    ops = replica.openings()
    info = json.loads((path / "id.json").read_text())
    require(
        info["protocol"] == replica.PROTOCOL == digest(replica.ROOT / "protocol.txt")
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
    require(
        list(map(lambda g: tuple(g["key"]), games)) == replica.schedule(), "coverage"
    )
    extra = Counter()
    groups = {"GQ": [], "GQ4": []}
    for g in games:
        i, x, y, seat = g["key"]
        op = ops[i]
        a.replay(op, dict(g, key=[i + 48, x, y, seat]))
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
    results = {k: measure(group) for k, group in groups.items()}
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
        runner=digest(Path(replica.__file__)),
        probe_auditor=digest(Path(probe.__code__.co_filename)),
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
