"""Origin173 red test. No on-disk changes. Exit 1 on semantic failure."""

import argparse
import collections
import json
import os
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("--repeat", type=int, default=20)
    args = p.parse_args()
    if args.repeat < 1:
        p.error("repeat must be positive")
    obj = dict(
        cmd="move",
        game="tictactoe",
        board=[1, 1, 0, -1, -1, 0, 0, 0, 0],
        player=1,
        controller_mode="quartz_prod",
        iters=4,
    )
    original = json.dumps(obj)
    other = original.replace('"board":', '"board" :')
    if original == other or json.loads(other) != obj:
        raise ValueError("invalid fixture")
    errors = 0
    for name, request in (("standard", original), ("space-before-colon", other)):
        proc = subprocess.run(
            [args.binary, "--server"],
            text=True,
            capture_output=True,
            input=(request + "\n") * args.repeat,
            timeout=30,
            env=dict(os.environ, QUARTZ173_PROD="1"),
        )
        responses = [json.loads(x) for x in proc.stdout.splitlines()]
        moves = [r.get("move") for r in responses]
        bad = sum(
            type(m) is not int
            or not 0 <= m < 9
            or obj["board"][m] != 0
            or m != 2
            or "error" in r
            for m, r in zip(moves, responses)
        )
        print(
            name,
            "rc",
            proc.returncode,
            "moves",
            dict(collections.Counter(map(str, moves))),
            "invalid_or_wrong",
            bad,
        )
        errors += bad + abs(len(moves) - args.repeat) + int(proc.returncode != 0)
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
