"""Midgame holdout generation and the fixed single-server clock contract."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import random
from .dev_replay import BIN, BINARY, DEV, OUT, digest, require
from . import future_mid as old
from .paid_cpu import LANES, MODELS

ROOT = OUT / "joint01"
REPORT = Path(__file__).resolve().parents[2] / "docs/research/quartz-joint-20270101"
N = 96


def depth(k):
    require(k in LANES, "unknown lane")
    return (32, 60, 42, 25, 49)[LANES.index(k)] // 2


def seed(k, i):
    require(k in LANES and i in range(N), "case")
    return 5701000 + 1000 * LANES.index(k) + i


def disjoint(a, b):
    require({r["orbit"] for r in a}.isdisjoint(r["orbit"] for r in b), "prior orbit")


def generate():
    from . import dev_learning as learn, deep_train as t

    require(digest(BIN) == BINARY, "binary")
    tr, ev, extra, further = t.f.panel()
    tr[t.f.LANE].extend(r for r, c in extra)
    ev[t.f.LANE].extend(r for r, c in further)
    history = old.load()
    panel = {}
    counts = {}
    with closing(learn.PlanesEncoder(BIN)) as enc:
        for li, k in enumerate(LANES):
            reject = Counter()
            rng = random.Random(570010 + li)
            seen = {learn.symmetry_orbit_key_v174(k, r) for r in tr[k] + ev[k]}
            seen.update(
                learn.symmetry_orbit_key_v174(k, enc.read(k, x["moves"]))
                for x in history[k]
            )
            blocked = {x["orbit"] for x in history[k]}
            prior = len(seen)
            rows = []
            for _ in range(30000):
                moves = []
                state = enc.read(k, moves)
                for ply in range(depth(k)):
                    if state["finished"]:
                        break
                    moves.append(rng.choice(state["legal"]))
                    state = enc.read(k, moves)
                if state["finished"] or len(state["legal"]) < 2:
                    reject["terminal_or_forced"] += 1
                    continue
                key = learn.symmetry_orbit_key_v174(k, state)
                if key in seen or key[2] in blocked:
                    reject["duplicate"] += 1
                    continue
                if any(enc.read(k, moves + [a])["finished"] for a in state["legal"]):
                    reject["terminal_child"] += 1
                    continue
                seen.add(key)
                i = len(rows)
                rows.append(
                    dict(
                        i=i,
                        seed=seed(k, i),
                        moves=moves,
                        legal=state["legal"],
                        player=state["player"],
                        orbit=key[2],
                    )
                )
                if len(rows) == N:
                    break
            require(len(rows) == N and len(seen) == N + prior, "support")
            counts[k] = dict(
                n=N,
                ply=depth(k),
                prior=prior,
                rejected=dict(reject),
                actions=sum(len(x["legal"]) for x in rows),
            )
            disjoint(history[k], rows)
            panel[k] = rows
            print(k, counts[k], flush=True)
    path = ROOT / "panel/positions.json"
    with path.open("x") as f:
        json.dump(panel, f)
    summary = dict(
        **DEV,
        prior_panel=digest(old.REPORT / "PANEL.json"),
        source=digest(Path(__file__)),
        binary=BINARY,
        design=digest(REPORT / "DESIGN.md"),
        panel=digest(path),
        lanes=counts,
    )
    with (ROOT / "panel/PANEL.json").open("x") as f:
        f.write(json.dumps(summary, indent=2) + "\n")


def load():
    h = json.loads((REPORT / "PANEL.json").read_text())
    p = ROOT / "panel/positions.json"
    require(
        h["prior_panel"] == digest(old.REPORT / "PANEL.json")
        and h["design"] == digest(REPORT / "DESIGN.md")
        and h["panel"] == digest(p)
        and h["source"] == digest(Path(__file__))
        and h["binary"] == digest(BIN) == BINARY,
        "identity",
    )
    x = json.loads(p.read_text())
    require(tuple(x) == LANES and len(MODELS) == 2, "domains")
    prev = old.load()
    for k, rows in x.items():
        disjoint(prev[k], rows)
        require(
            len(rows) == N and len({(r["player"], r["orbit"]) for r in rows}) == N,
            "sample",
        )
        for i, r in enumerate(rows):
            require(
                r["seed"] == seed(k, i)
                and r["i"] == i
                and len(r["moves"]) == depth(k)
                and len(set(r["legal"])) == len(r["legal"]) >= 2,
                "order",
            )
    return x


if __name__ == "__main__":
    generate()
