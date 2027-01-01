"""Calibrate a single hardware cost model for the full synchronous reclamation."""

from pathlib import Path
import json
import sys
import math
from contextlib import closing
import numpy as np
from scipy.optimize import nnls
from . import dev_replay as d
from .jan_latency_audit import outside_search
from .dev_latency import stats


def fit(folder):
    meta = json.loads((folder / "crossover.json").read_text())
    ledger = folder / "joined.jsonl"
    d.require(meta["joined"] == d.digest(ledger) and meta["requests"] == 2304, "ledger")
    rows = list(map(json.loads, ledger.read_text().splitlines()))
    d.require(
        all(
            ("jan_engine_ns" in row["response"]) == (row["version"] == "after")
            for row in rows
        ),
        "wrong group",
    )
    cache = {}
    elapsed = []
    x = []
    events = []
    groups = {}
    with closing(
        d.PersistentServerV13(d.BIN, env={"QUARTZ_V12_RULES_PROBE": "1"})
    ) as rules:
        for row in rows:
            if row["version"] != "after":
                continue
            r = row["response"]
            lo, hi = outside_search(r)
            drop = r["jan_engine_ns"]
            d.require(0 <= drop <= r["jan_engine_eval_ns"] <= hi, "invalid interval")
            req = row["request"]
            key = (req["game"], d.encode(req["moves"]))
            if key not in cache:
                p = rules.send(
                    dict(
                        cmd="move",
                        game=req["game"],
                        moves=req["moves"],
                        diagnostic_legal_only=True,
                    )
                )["response"]
                cache[key] = len(dict(p["actions"]))
            n = r["sims_total"]
            x.append([1, n, n * cache[key]])
            elapsed.append(drop)
            groups.setdefault(row["arm"], []).append(drop)
            if row["rtt_ns"] > 8000000:
                events.append(
                    dict(
                        lane=row["lane"],
                        arm=row["arm"],
                        engine_ns=drop,
                        rtt_ns=row["rtt_ns"],
                        server_ms=r["request_wall_ms"],
                        search_ms=r["wall_ms"],
                    )
                )
    d.require(len(elapsed) == 1152, "missing replies")
    beta, res = nnls(np.asarray(x, dtype=float), np.array(elapsed, dtype=float))
    return dict(
        **d.DEV,
        profile=meta,
        source=d.digest(Path(__file__)),
        events=events,
        measured={k: stats(v) for k, v in groups.items()},
        n=len(x),
        beta=beta.tolist(),
        coefficient_ns=[math.ceil(v) for v in beta],
        rmse=res / math.sqrt(len(x)),
        max_underestimate=float(max(np.array(elapsed) - np.asarray(x) @ beta)),
    )


if __name__ == "__main__":
    result = fit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        result["coefficient_ns"],
        result["rmse"],
        result["max_underestimate"],
        result["measured"],
    )
