"""Rebuild the crossover and paired CPU work deltas from the archived raw responses."""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

from . import jan_latency as original
from .dev_replay import DEV, digest, require, verify


def paired(rows):
    diffs = defaultdict(list)
    for row in rows:
        a, b = row["pair"]
        diffs[row["i"]].append(
            (
                b["rtt_ns"] - a["rtt_ns"],
                b["reply"]["sims_total"] - a["reply"]["sims_total"],
                b["reply"]["wall_ms"] - a["reply"]["wall_ms"],
            )
        )
    require(all(len(z) == 4 for z in diffs.values()), "missing repetition")
    keys = list(
        zip(
            *[
                tuple(median(values) for values in zip(*x, strict=True))
                for x in diffs.values()
            ],
            strict=True,
        )
    )
    return {
        name: dict(
            median=median(d),
            lower=sum(x < 0 for x in d),
            equal=sum(x == 0 for x in d),
            higher=sum(x > 0 for x in d),
        )
        for name, d in zip(
            ("delta_rtt_ns", "delta_sims", "delta_search_ms"), keys, strict=True
        )
    }


def outside_search(z):
    """Conservative ns interval after resolve, excluding measured search work."""
    d = z["budget_us"] - z["budget_reserve_us"] - z["search_budget_us"]
    require(z["search_budget_us"] > 50 and d >= 0, "clamped or invalid budget")
    upper = (
        round(z["request_wall_ms"] * 1_000_000)
        - round(z["wall_ms"] * 1_000_000)
        - 1000 * d
    )
    require(upper >= 0, "inconsistent timestamps")
    return max(0, upper - 999), upper


def residual(rows, side):
    bounds = [outside_search(r["pair"][side]["reply"]) for r in rows]
    return dict(
        n=len(bounds),
        lower_ns=original.stats([a for a, _ in bounds]),
        upper_ns=original.stats([b for _, b in bounds]),
        above_reserve=sum(a > 1_250_000 for a, _ in bounds),
        below_or_equal_reserve=sum(b <= 1_250_000 for _, b in bounds),
        above_when_server_late=sum(
            a > 1_250_000 and r["pair"][side]["reply"]["request_deadline_miss"]
            for r, (a, _) in zip(rows, bounds, strict=True)
        ),
    )


def audit(path):
    data = json.loads((path / "summary.json").read_text())
    raw = path / "paired.jsonl"
    require(
        digest(raw) == data["raw"]
        and data["source"] == original.SOURCE
        and data["code"] == digest(Path(original.__file__))
        and data["patch"] == digest(Path(original.__file__).with_suffix(".patch")),
        "evidence",
    )
    inputs = original.fixtures()
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    expected = product(("virtual", "wall"), range(4), range(138))
    for r, (clock, rnd, idx) in zip(rows, expected, strict=True):
        require(
            (r["clock"], r["rnd"], r["i"]) == (clock, rnd, idx), "incomplete sequence"
        )
        require(
            r["order"] == [(rnd + idx) % 2, 1 - (rnd + idx) % 2], "invalid crossover"
        )
        req = r["req"]
        require(
            len(r["pair"]) == 2 and req == original.request(inputs[idx], clock),
            "input mismatch",
        )
        for side in r["pair"]:
            z = side["reply"]
            verify(req, z, None, None)
            require(
                z["evaluator_kind"] == "none_seeded_rollout" and z["sims_total"] >= 2,
                "fallback",
            )
            if clock == "wall":
                require(
                    z["budget_reserve_us"] == 1250
                    and z["request_deadline_miss"] == (z["request_wall_ms"] > 8),
                    "deadline",
                )
        original.compare(r["pair"], clock)
    result = dict(
        **DEV,
        raw=digest(raw),
        summary=digest(path / "summary.json"),
        code=digest(Path(__file__)),
    )
    for clock in ("virtual", "wall"):
        selected = [r for r in rows if r["clock"] == clock]
        result[clock] = {}
        for k, expected in data[clock].items():
            group = [
                r
                for r in selected
                if k == "all"
                or k == r["req"]["game"]
                or k == r["req"]["controller_mode"]
            ]
            require(original.summarize(group, clock) == expected, "reported stats")
            result[clock][k] = paired(group)
            if clock == "wall":
                result[clock][k]["residual"] = [residual(group, s) for s in (0, 1)]
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, sort_keys=True))
