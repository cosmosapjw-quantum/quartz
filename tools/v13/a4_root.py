"""Retrospective, unshipped GQ4 root reuse. Only replay-verified dominance decisions."""

from collections import OrderedDict, Counter
from contextlib import closing
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path

from . import a3_confirm as flat, a3_runtime as rt, a4_package as pkg
from .dev_replay import require, digest, DEV

LIMIT = 2 * max(rt.CAP.values())


def key(game, moves):
    rt.history(game, moves)
    require(game in rt.CAP and len(moves) <= 120, "unsupported")
    return ("gq4/standard/3", game, 1 if len(moves) % 2 == 0 else -1, tuple(moves))


def bound(k, b, w, d):
    if b is None:
        return -1, -1
    if d == 0 and not k.startswith("othello"):
        return (-1, 1) if b.count(0) else (0, 0)
    children = flat.options(k, b, w)
    if not children:
        delta = b.count(w) - b.count(3 - w) if k.startswith("othello") else 0
        z = (delta > 0) - (delta < 0)
        return z, z
    if d == 0:
        return -1, 1
    lo = hi = -1
    for child in children.values():
        a, u = bound(k, child, 3 - w, d - 1)
        lo, hi = max(lo, -u), max(hi, -a)
        if lo == 1:
            break
    return lo, hi


def independent(k, moves):
    b, w = flat.recover(k, moves)
    require(b is not None and b.count(0) > 8, "exclude exact endings")
    table = []
    for action, child in flat.options(k, b, w).items():
        lo, hi = bound(k, child, 3 - w, 2)
        table.append((action, -hi, -lo))
    require(table, "terminal")
    return tuple(sorted(table))


def decide(table):
    for a, lo, hi in table:
        if all(a == i or lo >= u for i, _, u in table):
            return a, lo, hi
    return None


@dataclass(frozen=True)
class Proof:
    action: int
    lower: int
    upper: int
    nodes: int


class Roots:
    """Serial, per-generation cache. Reject incomplete or unverifiable evidence."""

    def __init__(self):
        self.entries = OrderedDict()

    def expire(self):
        self.entries.clear()

    def get(self, k, h):
        q = key(k, h)
        if q not in self.entries:
            return None
        self.entries.move_to_end(q)
        return self.entries[q]

    def admit(self, k, h, reply, *, sent):
        q = key(k, h)
        require(q == sent, "request identity")
        gate = reply["gq4"]
        require(
            gate["skipped"] is True
            and gate["probes_count"] == 0
            and gate["mode"] in ("proof", "veto"),
            "root only",
        )
        src = gate["proof"]
        require(
            type(src["nodes"]) is int
            and src["nodes"] > 0
            and all(type(x) is int for row in src["bounds"] for x in row),
            "format",
        )
        rows = independent(k, h)
        require(
            rows == tuple(map(tuple, src["bounds"])),
            f"root bounds {k} {h} {rows} {src}",
        )
        best = decide(rows)
        require(
            best is not None
            and type(reply["chosen_idx"]) is int
            and best[0] == reply["chosen_idx"] == gate["first"],
            "dominance",
        )
        return self._store(q, Proof(*best, src["nodes"]))

    def _store(self, q, proof):
        self.entries[q] = proof
        if len(self.entries) > LIMIT:
            self.entries.popitem(last=False)
        return self.entries[q]


def run():
    v = Path(os.environ["V4"])
    dest = v / "root"
    path = v / "clock/raw"
    binary = v / "install" / pkg.NAME / "bin/mcts_demo"
    require(digest(binary) == pkg.NATIVE, "engine")
    raw = {}
    counts = Counter()
    lanes = {}
    seen = set()
    repeated = Counter()
    pool = Roots()
    traces = []
    with closing(rt.PersistentServerV13(binary, env=rt.ENV)) as srv:
        for meta in sorted(path.glob("*.json")):
            data = meta.with_suffix(".gz")
            d = json.loads(meta.read_text())
            k = meta.stem
            require(
                digest(data) == d["raw"] and d["contract"]["engine"] == pkg.NATIVE,
                "binding",
            )
            raw[k] = d["raw"]
            lane = Counter()
            with gzip.open(data, "rt") as stream:
                for g in map(json.loads, stream):
                    require(g["lane"] == k, "lane")
                    lane["games"] += 1
                    local = Roots()
                    start = len(g["moves"]) - len(g["turns"])
                    for i, t in enumerate(g["turns"], start):
                        lane["turns"] += 1
                        if k not in rt.CAP:
                            continue
                        h = g["moves"][:i]
                        if rt.eligible(k, h):
                            lane["excluded_endings"] += 1
                            continue
                        r = t["response"]
                        require(
                            r["gq4"]["skipped"]
                            == (r["search_path"] == "gq4::root_certificate"),
                            "path",
                        )
                        cached = pool.get(k, h)
                        single = local.get(k, h)
                        if not r["gq4"]["skipped"]:
                            require(cached is single is None, "false hit")
                            lane["uncertified"] += 1
                            continue
                        require(
                            r["sims_total"] == r["gpu_blocks"] == r["blocks"] == 0
                            and not r["visit_probs"]
                            and r["root_value"] is None
                            and r["gq4"]["first"]
                            == t["action"]
                            == r["chosen_idx"]
                            == g["moves"][i],
                            "native",
                        )
                        lane["certificates"] += 1
                        lane["per_game_hits"] += int(single is not None)
                        lane["pooled_hits"] += int(cached is not None)
                        if single is None:
                            stamp = key(k, h)
                            z = srv.send(
                                dict(
                                    cmd="gq4_replay",
                                    game=k,
                                    moves=h,
                                    gq4="veto",
                                    gq4_trace=True,
                                )
                            )["response"]
                            single = local.admit(k, h, z, sent=stamp)
                            lane["audited_actions"] += len(z["gq4"]["proof"]["bounds"])
                            lane["audited_nodes"] += single.nodes
                            z["gq4"]["proof"].pop("ns")
                            z["gq4"].pop("proof_ns")
                            traces.append(dict(game=k, moves=h, reply=z))
                        if cached is None:
                            cached = pool._store(key(k, h), single)
                            lane["miss_nodes"] += cached.nodes
                            lane["miss_actions"] += len(z["gq4"]["proof"]["bounds"])

                        else:
                            lane["hit_source_nodes"] += cached.nodes
                        require(
                            single == cached and cached.action == t["action"], "replay"
                        )
                        seen.add(key(k, h))
                        repeated[str([cached.lower, cached.upper])] += 1
                        lane["action_sum"] += 1
            require(lane["games"] == 36, "games")
            lanes[k] = dict(lane)
            counts.update(lane)
    require(counts["games"] == 324 and set(raw) == set(pkg.FAMILY), "panel")
    trace = dest / "proofs.json"
    trace.write_text(json.dumps(traces, sort_keys=True))
    result = dict(
        **DEV,
        panel=raw,
        source=digest(Path(__file__)),
        engine=digest(binary),
        proofs=digest(trace),
        counts=dict(counts),
        lanes=lanes,
        intervals=dict(repeated),
        unique=len(seen),
        replayed=len(traces),
        capacity=LIMIT,
    )
    (dest / "ROOT.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(counts, repeated, len(seen), len(traces))


if __name__ == "__main__":
    run()
