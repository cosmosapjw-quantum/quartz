"""Prospective transfer of the frozen bound gate to 480 midgame requests."""

from pathlib import Path
import subprocess
import json
import sys
import time
from .dev_replay import DEV, digest, require
from . import future_cost_gate as gate

PIN = "421af5d484762ebcd04f9f1291ad297c69a2e14b837929a6c54675e0c18364a4"


def transfer(panel, binary):
    require(
        digest(panel) == PIN
        and digest(binary)
        == "08a5a8b3b48264764faf5d11a3ae2a244a2661878b9e10644cd9d91928aa5102",
        "pin",
    )
    samples = json.loads(panel.read_text())
    require(len(samples) == 5, "lanes")
    lanes = {}
    with subprocess.Popen(
        [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for lane, rows in samples.items():
                require(len(rows) == 96, "cases")
                lanes[lane] = []
                for i, x in enumerate(rows):
                    start = time.perf_counter_ns()
                    print(lane, *x["moves"], file=proc.stdin, flush=True)
                    player, nodes, ns, bounds = json.loads(proc.stdout.readline())
                    require(
                        x["i"] == i
                        and player == x["player"]
                        and [b[0] for b in bounds] == x["legal"],
                        "alignment",
                    )
                    chosen = gate.choose(bounds)
                    check_ns = time.perf_counter_ns() - start
                    require(check_ns >= ns > 0 and nodes > 1, "timer")
                    lanes[lane].append(
                        dict(
                            i=i,
                            seed=x["seed"],
                            orbit=x["orbit"],
                            chosen_idx=chosen,
                            bounds=bounds,
                            nodes=nodes,
                            ns=ns,
                            check_ns=check_ns,
                        )
                    )
        finally:
            proc.stdin.close()
    require(proc.returncode == 0, "status")
    return dict(
        **DEV,
        panel=PIN,
        source=digest(Path(__file__)),
        gate=digest(binary),
        rule=digest(Path(gate.__file__)),
        lanes=lanes,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    print(
        json.dumps(
            transfer(
                path.parent / "panel/positions.json", path / "proof1/future_cost_gate"
            ),
            ensure_ascii=False,
        )
    )
