"""Differential testing on saved games, seeded trajectories and exact transcripts."""

from collections import Counter
import json
from pathlib import Path
import random
import importlib.util
import resource
import os
import time
from prototype.gq4 import adapter
from .dev_replay import DEV, digest, require, OUT
from .future_sign_eval import KIT
from .joint_arena import PROOF, GATE

ROOT = OUT / "proto01"
REPORT = Path(__file__).resolve().parents[2] / "docs/research/quartz-proto-20270101"
LANES = ("hex5", "gravity_connect4", "othello6", "othello8", "gomoku7")


def verify_probes(original, actual, bounds):
    known = {a for a, lo, hi in bounds if hi == -1 or lo >= 0}
    expected = [(p["a"], p["table"]) for p in original if p["a"] not in known]
    require(expected == [(a, z) for a, _, z in actual], "probe substitution")


def histories(g, origins):
    moves = list(origins[g["key"][0]]["moves"])
    for r in g["moves"]:
        if r["arm"] == "GQ4":
            yield moves.copy(), r
        moves.append(r["best"])


def corpus(name):
    root = (ROOT / "k04" if name == "k04" else OUT / "joint01" / name) / "measured"
    report = (
        REPORT / "ARENA.json"
        if name == "k04"
        else REPORT.with_name("quartz-joint-20270101") / (name.upper() + ".json")
    )
    record = json.loads(report.read_text())
    log, info = root / "games.jsonl", root / "id.json"
    require(
        digest(log) == record["raw"] and digest(info) == record["id"],
        "transcript identity",
    )
    origins = json.loads(info.read_text())["openings"]
    with log.open() as fh:
        for g in map(json.loads, fh):
            yield from histories(g, origins)


def compare(gate, old, kit, name):
    count = Counter()
    a, b, c = [], [], []
    requests = []
    for m, r in corpus(name):
        result = gate.choose("gomoku7", m, lambda: (r["proposed"], r["visits"]))
        table = r["cert"]["bounds"]
        require(
            result.action == r["best"]
            and result.skipped == r["skipped"]
            and result.proof["bounds"] == table,
            "selection",
        )
        probes = r.get("probes", [])
        verify_probes(probes, result.probes, table)
        count.update(
            moves=1,
            roots=len(table),
            skips=int(result.skipped),
            probes=len(probes),
            executed=len(result.probes),
            changes=int(result.action != result.first),
        )
        for p in probes:
            requests.append(([*m, p["a"]], p["table"]))

    def query(s, h):
        start = time.monotonic_ns()
        r = s.query("gomoku7", h)
        return r, time.monotonic_ns() - start

    for s in (gate, old):
        query(s, requests[0][0])
    passes = []
    for j, seq in enumerate((requests, requests[::-1])):
        work = Counter()
        for i, (h, z) in enumerate(seq):
            for t, s in (
                [("old", old), ("new", gate)]
                if i % 2 == 0
                else [("new", gate), ("old", old)]
            ):
                r, wall = query(s, h)
                require(r["bounds"] == z, "original interval")
                work.update(
                    {t + "_ns": r["ns"], t + "_ipc": wall, t + "_nodes": r["nodes"]}
                )
                if not j:
                    target = a if t == "old" else b
                    target.extend(v for row in r["bounds"] for v in row)
            if not j:
                c.extend(v for row in z for v in row)
        passes.append(work)
    metrics = kit.compare_vectors(a, b, c)
    require(metrics["candidate_mse"] == 0 and metrics["baseline_mse"] == 0, "accuracy")
    return dict(count, intervals=len(c) // 3, passes=passes, metrics=metrics)


def games(new, old):
    rng = random.Random(1198403)
    out = {}
    for lane in LANES:
        stats = Counter()
        cap = adapter.GAMES[lane]
        for _ in range(20):
            m = []
            for _ in range(130):
                try:
                    r = old.query(lane, m)
                except ValueError:
                    raise
                z = r["bounds"]
                require(new.query(lane, m)["bounds"] == z, "rule")
                stats.update(
                    positions=1,
                    bounds=len(z),
                    passes=int(lane.startswith("othello") and z[0][0] == cap - 1),
                )
                if (stats["positions"] - 1) % 12 == 3 and adapter.certified(z) is None:
                    first = rng.choice(z)[0]
                    ans = new.choose(lane, m, lambda: (first, [(first, 1.0)]))
                    expected = first
                    for i in [first] + [row[0] for row in z if row[0] != first]:
                        # A terminal child has a singleton exact interval.
                        lo, hi = next(row[1:] for row in z if row[0] == i)
                        if hi == -1:
                            continue
                        if (
                            lo >= 0
                            or max(t[1] for t in old.query(lane, [*m, i])["bounds"]) < 1
                        ):
                            expected = i
                            break
                    require(ans.action == expected, "post")
                    stats.update(post=1)
                m.append(rng.choice(z)[0])
                try:
                    new.query(lane, m)
                except ValueError as e:
                    require(str(e) == "terminal", "terminal")
                    break
            else:
                raise ValueError("no endpoint")
        out[lane] = dict(stats)
    return out


def main():
    k = OUT / "paid01/kit_core.py"
    exe = ROOT / "speed/proto_gate"
    require(digest(k) == KIT and digest(PROOF) == GATE, "reference")
    spec = importlib.util.spec_from_file_location("kit", k)
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    summary = dict(
        **DEV,
        source=digest(Path(__file__)),
        gate=digest(exe),
        reference=GATE,
        adapter=digest(Path(adapter.__file__)),
        kit=KIT,
    )
    with adapter.Gate(exe) as new, adapter.Gate(PROOF) as old:
        for tag in ("veto", "replica", "k04"):
            summary[tag] = compare(new, old, kit, tag)
            print(tag, summary[tag]["intervals"], flush=True)
        summary["games"] = games(new, old)
    summary["max_child_rss_kib"] = resource.getrusage(
        resource.RUSAGE_CHILDREN
    ).ru_maxrss
    path = Path(os.environ["L"]) / "replay/REPLAY.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["games"])


if __name__ == "__main__":
    main()
