"""Compare the diagnostic input byte-for-byte against the production Rust encoder."""

import hashlib
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyspiel

from exp_f_learning167 import othello8_item


def verify():
    game = pyspiel.load_game("othello")
    rng = random.Random(167)
    expected = []
    games = []
    side_counts = [0, 0]
    pass_count = 0
    # Cover both turns, a forced pass and the turn following a pass.
    while len(expected) < 100 or pass_count == 0:
        state = game.new_initial_state()
        moves = []
        placements = 0
        while not state.is_terminal():
            item = othello8_item(state)
            planes = item["planes"]
            if planes.shape != (256,) or planes.dtype != np.float32:
                raise ValueError("expected four contiguous float32 planes")
            if item["ply"] != placements:
                raise ValueError("placement count changed on a pass")
            if not moves and planes.reshape(4, 64).sum(axis=1).tolist() != [
                2,
                2,
                4,
                64,
            ]:
                raise ValueError("initial Othello8 planes differ")
            expected.append(planes.astype("<f4", copy=False).tobytes())
            side_counts[state.current_player()] += 1
            action = rng.choice(item["legal"])
            pass_count += action == 64
            placements += action != 64
            moves.append(action)
            state.apply_action(action)
        games.append(" ".join(map(str, moves)))

    source = Path(__file__).with_name("othello_oracle") / "planes.rs"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "planes"
        subprocess.run(
            ["rustc", "--edition=2021", "-Awarnings", "-O", source, "-o", binary],
            check=True,
        )
        raw = subprocess.check_output(
            [binary], input=("\n".join(games) + "\n").encode()
        )
    if len(raw) != len(expected) * 1024:
        raise ValueError("Rust encoder returned the wrong number of plane bytes")
    for idx, record in enumerate(expected):
        if raw[idx * 1024 : (idx + 1) * 1024] != record:
            raise ValueError(f"Rust/OpenSpiel bitwise plane mismatch at position {idx}")
    return {
        "seed": 167,
        "games": len(games),
        "positions": len(expected),
        "by_side": side_counts,
        "passes": pass_count,
        "plane_bytes": len(raw),
        "mismatches": 0,
        "planes_sha256": hashlib.sha256(raw).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
