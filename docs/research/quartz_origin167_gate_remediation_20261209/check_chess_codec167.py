"""Verify Python decoding against all native legal moves in 500 terminal games."""

import argparse
import json
import subprocess
from pathlib import Path

from qcn_rt167 import decode_chess_action


def check(records):
    if records["games"] != 500 or records["plies"] <= 0:
        raise ValueError("incomplete trajectory set")
    total = underpromotions = 0
    for (side, action, src, dst, under), count in records["tuples"]:
        f, t, _, piece = decode_chess_action(action, side)
        if (f, t, piece) != (src, dst, under) or count <= 0:
            raise ValueError(f"invalid native/Python move: {side=} {action=}")
        total += count
        if under:
            underpromotions += count
    if total < records["plies"] or not underpromotions:
        raise ValueError("missing native legal moves or underpromotions")
    return {
        "games": records["games"],
        "plies": records["plies"],
        "legal_actions": total,
        "underpromotions": underpromotions,
        "seed": records["seed"],
        "mismatches": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/mcts_demo"))
    args = parser.parse_args()
    records = json.loads(
        subprocess.check_output([args.binary, "--coevol166", "chess_codec_verify"])
    )
    print(json.dumps(check(records), indent=2))
