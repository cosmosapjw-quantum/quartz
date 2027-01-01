"""Reproduce CPU UCI pressure traces with a mock engine and real Rust rule probes.

Run under one CPU affinity mask. Writes a new file to the caller-selected path.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import chess
from tools.v13 import a7_clock, a6_cycle
import argparse
from tools.v13.dev_cost import digest
from runpy import run_path
from contextlib import closing
from tools.v13 import a6_play, dev_learning, a7_uci
from tools.v13.a6_rules import index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("run under taskset on a single logical CPU")
    if args.output.exists():
        parser.error("choose a new file")
    out = dict(
        python=sys.version.split()[0],
        chess=chess.__version__,
        load_start=os.getloadavg(),
        runner_sha256=digest(Path(a7_clock.__file__)),
        service_sha256=digest(a6_cycle.wire()),
        unit="ns",
        protocols=[],
    )
    for width in (1, 4):
        with ThreadPoolExecutor(max_workers=width) as pool:
            runs = list(pool.map(a7_clock.run, [False] * width))
        assert all(len(r["rows"]) == 8 for r in runs)
        out["protocols"].append(dict(parallel=width, runs=runs))
    out["load_end"] = os.getloadavg()
    out["long"] = []
    moves = run_path("tests/test_v13_a7_uci.py")["long_history"]()
    with (
        closing(dev_learning.PlanesEncoder(a6_cycle.wire())) as enc,
        a6_play.c.LegalProbe(a6_cycle.wire()) as probe,
    ):
        for n in (1023, 1024, 1025):
            b = a7_uci.position(["startpos", "moves"] + moves[:n])
            table = a7_uci.ChessProbe(probe).read("chess", moves[:n])
            state = enc.read("chess", [index(m) for m in b.move_stack])
            a6_play.c.legal(b, table, state["legal"])
            assert a6_play.c.outcome(b, state) is None
            assert table == {index(m): m.uci() for m in b.legal_moves}
            out["long"].append(
                dict(
                    plies=n,
                    legal_actions=len(table),
                    fen=b.fen(),
                    terminal=state["finished"],
                )
            )
    path = args.output
    with path.open("x") as f:
        print(json.dumps(out, indent=2, allow_nan=False), file=f)
    for p in out["protocols"]:
        print(
            p["parallel"],
            [
                [
                    (r["case"], round(r["gui_ns"] / 1e6, 3), r["clock_result"])
                    for r in run["rows"]
                ]
                for run in p["runs"]
            ],
        )
    print(out["long"], out["load_start"], out["load_end"])


if __name__ == "__main__":
    main()
