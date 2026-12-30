"""P0-A/B paired-clock regression audit. Store every attempt in a fresh folder."""

import json
import statistics
from pathlib import Path
from contextlib import closing
from collections import Counter
from .dev_tactical import d, ROOT, oracle


def traced(binary, folder, n=50):
    side = folder / "blocks.jsonl"
    upstream = folder / "transport.jsonl"
    rows = []
    with closing(
        d.PersistentServerV13(
            binary,
            env={
                "QUARTZ_V12_BLOCK_LOG": str(side),
                "QUARTZ_DEV_LATENCY_LOG": str(upstream),
            },
        )
    ) as srv:
        for t in range(n):
            for virtual in [False, True] if not t % 2 else [True, False]:
                req = d.request("gomoku15", ROOT, d.A, 173, False, "virtual")
                if not virtual:
                    del req["virtual_clock_blocks"], req["virtual_clock_step_ns"]
                    req["hard_budget"] = True
                r = srv.send(req)
                z = r["response"]
                d.require(
                    z["budget_scope"] == "search"
                    and z["budget_us"] == 8000
                    and z["evaluator_kind"] == "none_seeded_rollout",
                    "request",
                )
                d.require(z["clock"] == ("virtual" if virtual else "wall"), "clock")
                rows.append(dict(i=len(rows), rtt_ns=r["rtt_ns"], **z))
    trace = list(map(json.loads, side.read_text().splitlines()))
    latency = list(map(json.loads, upstream.read_text().splitlines()))
    for r, a, b in zip(rows, trace, latency, strict=True):
        d.require(
            r["blocks"] == len(a) and r["chosen_idx"] in set(range(225)) - set(ROOT),
            "bad work",
        )
        if a:
            r["tactical"] = a[0]["tactical"]
            r["last_start_ns"] = a[-1]["start_ns"]
            r["last_cost_ns"] = a[-1]["cost_ns"]
        elif r.get("policy_source") == "certified_unique_defense":
            d.require(
                r["root_value"] is None
                and not r["value_available"]
                and r["gpu_blocks"] == r["sims_total"] == 0
                and r["visit_probs"] == [[114, 1.0]],
                "unearned value",
            )
            r["tactical"] = dict(exit="certified_unique_defense")
    ledger = folder / "requests.json"
    ledger.write_text(d.encode(rows) + "\n")
    return dict(
        exits={
            c: dict(Counter(r["tactical"]["exit"] for r in rows if r["clock"] == c))
            for c in ("wall", "virtual")
        },
        by_clock=summary(rows),
        files={p.name: d.digest(p) for p in [side, upstream, ledger]},
        binary=d.digest(binary),
    )


def summary(rows):
    out = {}
    for clock in ("wall", "virtual"):
        x = [r for r in rows if r["clock"] == clock]
        d.require(x and len(x) * 2 == len(rows), "unbalanced")
        out[clock] = dict(
            n=len(x),
            wrong=sum(r["chosen_idx"] != 114 for r in x),
            search_over=sum(r["deadline_miss"] for r in x),
            rtt_over=sum(r["rtt_ns"] > 8_000_000 for r in x),
            p50_rtt_ns=statistics.median(r["rtt_ns"] for r in x),
            p95_rtt_ns=sorted(r["rtt_ns"] for r in x)[(95 * len(x) + 99) // 100 - 1],
        )
    return out


def measure(folder, binaries):
    folder.mkdir()
    report = dict(**d.DEV, oracle=oracle(), modes={})
    for mode, path in binaries.items():
        dest = folder / mode
        dest.mkdir()
        report["modes"][mode] = traced(path, dest)
    (folder / "diagnosis.json").write_text(d.encode(report) + "\n")
    print(report)


if __name__ == "__main__":
    import sys

    measure(
        Path(sys.argv[1]),
        {k: Path(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])},
    )
