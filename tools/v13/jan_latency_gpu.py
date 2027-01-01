"""Post hoc attribution from the existing real-time GPU crossover. No new calls."""

from pathlib import Path
import json
import sys

from .jan_latency_audit import outside_search
from .dev_replay import DEV, digest, require
from .jan_latency import stats


def summarize(entries):
    x = []
    for r in entries:
        z = r["response"]
        require(
            z["clock"] == "wall"
            and z["budget_scope"] == "request"
            and z["budget_us"] == 8000
            and z["budget_reserve_us"] == 1250,
            "incompatible budget",
        )
        lo, hi = outside_search(z)
        x.append(
            dict(
                lane=r["lane"],
                model=r["model"],
                search_ms=z["wall_ms"],
                request_ms=z["request_wall_ms"],
                rtt_ns=r["rtt_ns"],
                lower_ns=lo,
                upper_ns=hi,
            )
        )
    return dict(
        lower_ns=stats([q["lower_ns"] for q in x]),
        above_reserve=sum(q["lower_ns"] > 1250000 for q in x),
        events=[q for q in x if q["rtt_ns"] > 8000000],
    )


def check(path, control):
    raw = path / "joined.jsonl"
    report = json.loads((path / "crossover.json").read_text())
    require(
        report["joined"] == digest(raw)
        and report["binaries"] == json.loads(control.read_text())["binaries"],
        "source mismatch",
    )
    rows = list(map(json.loads, raw.read_text().splitlines()))
    require(len(rows) == 2304, "coverage")
    result = dict(
        **DEV,
        raw=digest(raw),
        cpu=digest(control),
        crossover=digest(path / "crossover.json"),
        source=digest(Path(__file__)),
        groups={},
    )
    for label in ("before", "after"):
        for arm in ("quartz_prod", "fixed"):
            key = label + "_" + arm
            zs = [z for z in rows if z["version"] == label and z["arm"] == arm]
            require(len(zs) == 576, "unpaired arms")
            result["groups"][key] = summarize(zs)
            require(
                len(result["groups"][key]["events"])
                == report["breakdown"][key]["over"],
                "missing tail",
            )
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            check(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, indent=2
        )
    )
