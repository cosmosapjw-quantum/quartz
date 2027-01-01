"""Paired CPU-only request replay for the January development candidate."""

from contextlib import ExitStack, closing
from pathlib import Path
import json
import os
import sys
import tempfile

from . import dev_replay as d

BASE = d.OUT / "deeper"
CONTROL = BASE / "p0fix/rc-guard"
LEDGER = BASE / "guard/tmppxmww_pi/joined.jsonl"
PRIOR = "32242d4bb8fe2999ea631a67bcd1019d4ccc8d926cf2e6c1f1415963596458c2"
SOURCE = "1205e79dfc89205dc27a7c937ad6c2e9071b72c02e24bfe8b131486b2ecd056e"
ROUNDS = 4


def fixtures():
    d.require(d.digest(LEDGER) == SOURCE, "prior replay")
    inputs = {}
    for row in map(json.loads, LEDGER.read_text().splitlines()):
        req = row["request"]
        d.require(
            req["budget_us"] == 8000
            and req["budget_reserve_us"] == 1250
            and req["hard_budget"]
            and req["require_evaluator"],
            "request drift",
        )
        inputs[d.fingerprint(req)] = dict(req, require_evaluator=False)
    d.require(len(inputs) == 138, "distinct keys")
    return [inputs[k] for k in sorted(inputs)]


def request(x, clock):
    if clock == "wall":
        return dict(x)
    d.require(clock == "virtual", "clock")
    return d.request(
        x["game"], x["moves"], x["controller_mode"], x["seed"], False, "virtual"
    )


def observe(req, srv):
    ans = srv.send(req)
    r = ans["response"]
    d.verify(req, r, None, None)
    d.require(
        r["evaluator_kind"] == "none_seeded_rollout" and r["gpu_blocks"] == 0,
        "unexpected evaluator",
    )
    return dict(rtt_ns=ans["rtt_ns"], reply=r)


def compare(pair, clock):
    left, right = (z["reply"] for z in pair)
    if clock == "virtual":
        d.require(
            all(
                left[k] == right[k]
                for k in (
                    "visit_probs",
                    "chosen_idx",
                    "root_value",
                    "sims_total",
                    "blocks",
                    "gpu_blocks",
                    "focus_blocks",
                    "early_stopped",
                    "next_is_terminal",
                    "next_legal_count",
                )
            ),
            "virtual mismatch",
        )
    return left["chosen_idx"] != right["chosen_idx"]


def stats(v):
    v = sorted(v)
    return dict(
        n=len(v),
        p50=v[(len(v) - 1) // 2],
        p95=v[(95 * len(v) + 99) // 100 - 1],
        max=v[-1],
        total=sum(v),
    )


def summarize(rows, clock):
    sides = []
    for side in range(2):
        xs = [r["pair"][side] for r in rows]
        z = [x["reply"] for x in xs]
        timeouts = [x for x in xs if x["rtt_ns"] > 8_000_000]
        sides.append(
            dict(
                rtt_ns=stats([x["rtt_ns"] for x in xs]),
                sims=stats([q["sims_total"] for q in z]),
                search_ns=stats([round(q["wall_ms"] * 1e6) for q in z]),
                rtt_over=len(timeouts),
                late_search=sum(x["reply"]["wall_ms"] > 8 for x in timeouts),
                late_server=sum(
                    x["reply"]["wall_ms"] <= 8 < x["reply"]["request_wall_ms"]
                    for x in timeouts
                ),
                late_delivery=sum(x["reply"]["request_wall_ms"] <= 8 for x in timeouts),
                misses_relative_budget=sum(q["deadline_miss"] for q in z),
            )
        )
    changed = sum(compare(r["pair"], clock) for r in rows)
    return dict(before=sides[0], after=sides[1], different_action=changed)


def run(candidate):
    paths = [CONTROL, candidate]
    hashes = list(map(d.digest, paths))
    d.require(hashes[0] == PRIOR and hashes[1] != PRIOR, "binaries")
    d.require(
        not any(
            os.environ.get(k)
            for k in (
                "QUARTZ_TREE_PROBE",
                "QUARTZ_V12_BLOCK_LOG",
                "QUARTZ_DEV_LATENCY_LOG",
                "QUARTZ_DEV_CERTIFIED_DEFENSE",
            )
        ),
        "external intervention",
    )
    root = d.OUT / "jan01/latency"
    folder = Path(tempfile.mkdtemp(dir=root))
    print(folder, flush=True)
    inputs = fixtures()
    ledger = folder / "paired.jsonl"
    with ledger.open("x") as out, ExitStack() as stack:
        servers = [
            stack.enter_context(closing(d.PersistentServerV13(p))) for p in paths
        ]
        for clock in ("virtual", "wall"):
            for rnd in range(ROUNDS):
                for i, original in enumerate(inputs):
                    req = request(original, clock)
                    order = [0, 1] if (i + rnd) % 2 == 0 else [1, 0]
                    pair = [None, None]
                    for side in order:
                        pair[side] = observe(req, servers[side])
                    out.write(
                        d.encode(
                            dict(
                                clock=clock,
                                i=i,
                                rnd=rnd,
                                req=req,
                                order=order,
                                pair=pair,
                            )
                        )
                        + "\n"
                    )
                    compare(pair, clock)
    rows = list(map(json.loads, ledger.read_text().splitlines()))
    d.require(
        len(rows) == 2 * ROUNDS * len(inputs) and list(map(d.digest, paths)) == hashes,
        "incomplete",
    )
    result = dict(
        **d.DEV,
        source=SOURCE,
        code=d.digest(Path(__file__)),
        patch=d.digest(Path(__file__).with_suffix(".patch")),
        binaries=hashes,
        raw=d.digest(ledger),
        requests=2 * len(rows),
        unique=len(inputs),
    )
    for clock in ("virtual", "wall"):
        sel = [r for r in rows if r["clock"] == clock]
        result[clock] = {
            key: summarize(
                [
                    r
                    for r in sel
                    if key in ("all", r["req"]["controller_mode"], r["req"]["game"])
                ],
                clock,
            )
            for key in ["all", d.A, d.B, *d.GAMES]
        }
        print(clock, result[clock]["all"], flush=True)
    (folder / "summary.json").write_text(d.encode(result) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
