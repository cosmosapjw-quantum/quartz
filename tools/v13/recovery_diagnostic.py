"""Historical sensitivity only. Run with -m tools.v13.recovery_diagnostic RAW RUN."""

import gzip
import json
from pathlib import Path
import sys
from tools.v13.joint_power import LANES, STRATA, chess_bound, simulate


def main(raw, run):
    strata = {}
    caps = None
    for name in STRATA:
        folder = raw / "G01_k4" / name
        record = json.loads((folder / "stratum_done.json").read_text())
        sizes = {l: record["lanes"][l]["M_cap"] for l in LANES}
        if caps is not None and caps != sizes:
            raise ValueError("inconsistent limits")
        caps = sizes
        scores = [0.0] * 900
        n = {l: [0] * 900 for l in LANES}
        d = {l: [0] * 900 for l in LANES}
        for g in map(json.loads, (folder / "games.jsonl").read_text().splitlines()):
            scores[g["round"]] += g["score"] / (
                28 if g["lane"].startswith(("othello", "gomoku")) else 14
            )
        with gzip.open(folder / "moves.jsonl.gz", "rt") as f:
            for x in map(json.loads, f):
                if x["s"] == "rc":
                    n[x["l"]][x["r"]] += 1
                    d[x["l"]][x["r"]] += int(x["rtt_ns"] > 8000000)
        strata[name] = dict(
            round_scores=scores,
            lane_n=n,
            lane_d=d,
            errors=0,
            gt100ms_rc=record["rc_gt100ms"],
        )
    # An illustrative hazard (one fatal event per 10 million requests),
    # never the failure rate used to size or approve a future RC.
    ans = simulate(
        strata,
        caps,
        k=4,
        b=900,
        replications=10000,
        seed=20261229,
        hazard=1e-7,
        block=3,
    )
    p = json.loads((run / "attempt-11/C08/pilot.json").read_text())
    print(
        json.dumps(
            dict(
                historical_only=True,
                eligible_for_confirmation=False,
                k9_bound=chess_bound(p),
                k4_conditional=ans,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
