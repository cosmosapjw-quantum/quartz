"""Fresh, orbit-separated self-play. Preserve the measured visits before proof repair."""

from collections import Counter
from contextlib import closing
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
import subprocess
from time import monotonic
from unittest.mock import patch

from . import alpha_transport as t, alpha_play_plan as ap, dev_replay as d
from .dev_replay import require, digest, fingerprint

ROOT = d.OUT / "alpha03"
DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha3-20270101"
LANES = ap.NATIVE


def argmax(p):
    a = max(p, key=p.get)
    return a if sum(v == p[a] for v in p.values()) == 1 else None


def targets(visits, bounds):
    raw = {a: F(v) for a, v in visits}
    z = sum(raw.values())
    require(len(raw) == len(visits) and abs(z - 1) < 1e-5, "bad visits")
    p = {a: v / z for a, v in raw.items()}
    q, g = t.transport(p, bounds)
    c = t.conditional(p, bounds)
    require(
        t.lower(q, p, bounds) == g >= 0 and sum(q.values()) == sum(c.values()) == 1,
        "certificate",
    )
    a, b = argmax(p), argmax(q)
    return dict(CC=p, PR=c, TR=q), dict(
        gain=str(g),
        original=a,
        corrected=b,
        strict=a is not None and b is not None and a != b,
        distinct=any(q[i] != c.get(i, 0) for i in q),
        conditional_min=str(t.lower(c, p, bounds)),
    )


def historic(enc, learn):
    from . import (
        fusion_reader as f,
        joint_heads as h,
        jan_arena as j,
        online_arena,
        future_head,
        joint_heads_play,
        proto_heads,
    )

    train, test, ev = ap.training()
    jan, _ = j.preflight()
    earlier = [jan, ap.read(ap.PLAN)] + [
        ap.read(m.ROOT / "design.json")
        for m in (online_arena, future_head, joint_heads_play, proto_heads)
    ]
    auth = ap.read(f.PANEL / "inputs.json")

    def key(k, r):
        return learn.symmetry_orbit_key_v174(k, r)[2]

    blocked = {}
    for k in d.GAMES:
        s = {key(k, r) for r in train[k] + test[k]}
        s.update(o["opening_hash"] for bank in auth.values() for o in bank[k])
        s.update(o["opening_hash"] for z in earlier for o in z["ops"][k])
        if k == f.LANE:
            s.update(key(k, r) for r, _ in ev)
        if k in LANES:
            with gzip.open(f.PANEL / (k + ".jsonl.gz"), "rt") as fp:
                s.update(
                    key(k, r)
                    for pair in map(json.loads, fp)
                    for g in pair["games"]
                    for r in g["rows"]
                )
            prefixes = set()
            for path in ap.ROOT.glob("*-" + k + "-*.jsonl.gz"):
                with gzip.open(path, "rt") as fp:
                    for g in map(json.loads, fp):
                        prefixes.update(
                            tuple(g["moves"][: x["ply"]]) for x in g["turns"]
                        )
            s.update(key(k, enc.read(k, list(m))) for m in sorted(prefixes))
        blocked[k] = s
    require(digest(h.verify.PANEL) == h.verify.PIN, "heldout")
    for row in map(json.loads, h.verify.PANEL.read_text().splitlines()):
        k = row["lane"]
        blocked[k].add(key(k, enc.read(k, row["moves"])))
    return blocked


def schedule(enc, learn, blocked):
    clock = {}
    pools = learn.opening_pools(enc, d.BIN, learn.ALL_LANES, "L04_dev_alpha03_clock")
    for k in d.GAMES:
        clock[k] = [
            op
            for op in pools["eval"][k] + pools["train"][k]
            if op["opening_hash"] not in blocked[k]
        ][:3]
        require(len(clock[k]) == 3, k + " clock")
        blocked[k].update(o["opening_hash"] for o in clock[k])
    games = {k: [] for k in LANES}
    for j in range(10):
        bank = learn.opening_pools(enc, d.BIN, LANES, "L04_dev_alpha03_train_" + str(j))
        for k in LANES:
            seen = blocked[k] | {o["opening_hash"] for o in games[k]}
            for op in bank["train"][k] + bank["eval"][k]:
                if len(games[k]) < 96 and op["opening_hash"] not in seen:
                    games[k].append(op)
                    seen.add(op["opening_hash"])
        if all(len(v) == 96 for v in games.values()):
            break
    require(all(len(v) == 96 for v in games.values()), "opening count")
    return dict(
        clock=clock,
        games=games,
        blocked={k: [len(s), fingerprint(sorted(s))] for k, s in blocked.items()},
    )


def one(*args):
    return dict(d.request(*args), virtual_clock_blocks=1)


def raw(enc, learn, srv, gate, k, op, i):
    from .joint_heads import project

    seed = 17000000 + LANES.index(k) * 1000000 + i * 1000
    with patch.object(learn, "request", one):
        game = learn.selfplay(srv, enc, k, op, d.A, seed, i)
    require(game["outcome"] is not None, "unfinished")
    rows = []
    for r in game["rows"]:
        m = game["moves"][: r["ply"]]
        print(k, *m, file=gate.stdin, flush=True)
        player, nodes, _, bounds = json.loads(gate.stdout.readline())
        require(r["player"] == player and r["legal"] == [b[0] for b in bounds], "legal")
        _, report = targets(r["visit_probs"], bounds)
        M = max(x[1] for x in bounds)
        rows.append(
            dict(
                orbit=learn.symmetry_orbit_key_v174(k, r)[2],
                moves=m,
                visits=r["visit_probs"],
                chosen=r["chosen_idx"],
                z=r["z"],
                value=project(r["z"], bounds),
                player=player,
                nodes=nodes,
                bounds=bounds,
                sims=r["sims"],
                survivors=sum(u >= M for a, lo, u in bounds),
                **report,
            )
        )
    return dict(
        lane=k,
        role="train" if i < 72 else "eval",
        gid=i,
        seed=seed,
        moves=game["moves"],
        rows=rows,
    )


def select(games, blocked):
    used = set()
    result = []
    counts = {}
    for g in games:
        k = g["lane"]
        c = counts.setdefault(k + "/" + g["role"], Counter())
        c["games"] += 1
        for r in g["rows"]:
            c.update(rows=1, nodes=r["nodes"], sims=r["sims"])
            key = (k, r["orbit"])
            if key[1] in blocked[k] or key in used:
                c["excluded"] += 1
                continue
            used.add(key)
            if F(r["gain"]) == 0:
                c["zero_gain"] += 1
                continue
            c.update(
                positive=1,
                strict=int(r["strict"]),
                distinct=int(r["distinct"]),
                unique=int(r["survivors"] == 1),
                tied=int(None in (r["original"], r["corrected"])),
                projected=int(r["value"] != r["z"]),
            )
            result.append(dict(lane=k, role=g["role"], gid=g["gid"], **r))
    return counts, result


def run(dst):
    from . import dev_learning as learn, joint_heads as h

    require(digest(d.BIN) == d.BINARY and digest(h.GATE) == h.GATE_SHA, "tools")
    dst.mkdir()
    tic = monotonic()
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        closing(
            d.PersistentServerV13(
                d.BIN, env={"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1"}
            )
        ) as srv,
        subprocess.Popen(
            [str(h.GATE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as gate,
    ):
        blocked = historic(enc, learn)
        plan = schedule(enc, learn, blocked)
        (dst / "opens.json").write_text(d.encode(plan))
        print("frozen", fingerprint(plan), flush=True)
        games = []
        with gzip.open(dst / "raw.gz", "xt", compresslevel=1) as fp:
            for k, ops in plan["games"].items():
                for i, op in enumerate(ops):
                    g = raw(enc, learn, srv, gate, k, op, i)
                    fp.write(d.encode(g) + "\n")
                    games.append(g)
                print(k, len(games), round(monotonic() - tic, 2), flush=True)
        gate.stdin.close()
    require(gate.returncode == 0 and len(games) == 480, "generation")
    counts, rows = select(games, blocked)
    (dst / "rows.json").write_text(d.encode(rows))
    out = dict(
        **d.DEV,
        protocol=digest(DOC / "PROTOCOL.md"),
        source=digest(Path(__file__)),
        binary=d.BINARY,
        gate=h.GATE_SHA,
        opens=fingerprint(plan),
        raw=digest(dst / "raw.gz"),
        panel=fingerprint(rows),
        counts=counts,
        elapsed=monotonic() - tic,
    )
    print(counts, flush=True)
    (dst / "DATA.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run(ROOT / "data/run")
