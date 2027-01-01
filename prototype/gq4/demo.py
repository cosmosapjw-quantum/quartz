"""Reproduce a real decision from the four-ply development matches offline."""

import argparse
from pathlib import Path
from adapter import Gate


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--gate", type=Path, default=Path(__file__).parent / "bin/proto_gate"
    )
    args = p.parse_args()
    history = [0, 17, 4, 3, 10, 25, 16, 22]
    visits = [
        (18, 0.4285714328289032),
        (39, 0.4642857015132904),
        (47, 0.0357142873108387),
        (1, 0.01785714365541935),
        (37, 0.01785714365541935),
        (14, 0.01785714365541935),
        (7, 0.01785714365541935),
    ]

    def recorded():
        return 39, visits

    with Gate(args.gate) as gate:
        base = gate.choose("gomoku7", history, recorded, veto=False)
        candidate = gate.choose("gomoku7", history, recorded)
        if base.action != 39 or candidate.action != 8 or candidate.skipped:
            raise RuntimeError("decision mismatch")
        print(f"Original MCTS proposal {base.action}, GQ4 action {candidate.action}")
        print("Checked", [z[0] for z in candidate.probes])


if __name__ == "__main__":
    main()
