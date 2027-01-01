#!/usr/bin/env python3
"""Decision parity between server binaries on requests that are valid under both contracts.

For every production lane, openings come from the server's own `sample_openings`; each opening is
played forward and, at every ply, the same request goes to every binary. Requests are
deterministic: virtual clock, fixed seeds, RAYON_NUM_THREADS=1, no evaluator (CPU rollouts).
Alternating-placement lanes also get the equivalent `board` + `player` request. The comparison
covers move, chosen index, visit distribution, simulation and block counts and root value.

usage: decision_parity.py <out.json> <name>=<binary> <name>=<binary> [...]
The first binary is the reference whose moves advance the trajectories.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
BOARD_SIZE = {
    "tictactoe": 9,
    "gravity_connect4": 42,
    "hex5": 25,
    "gomoku7": 49,
    "gomoku15_omok": 225,
}
KEYS = (
    "move",
    "chosen_idx",
    "move_str",
    "visit_probs",
    "sims_total",
    "blocks",
    "root_value",
    "error_code",
)
OPENINGS, PLIES = 4, 16


class Server:
    def __init__(self, path: str):
        env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for k in ("QUARTZ174_REQUIRE_EVALUATOR", "QUARTZ173_PROD", "QUARTZ174_PROD"):
            env.pop(k, None)
        self.p = subprocess.Popen(
            [path, "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )

    def send(self, req: dict) -> dict:
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("server closed")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.p.stdin.write('{"cmd":"quit"}\n')
            self.p.stdin.flush()
        except BrokenPipeError:
            pass
        self.p.wait(timeout=30)


def board_from_moves(lane: str, moves: list) -> list[int]:
    b = [0] * BOARD_SIZE[lane]
    for i, m in enumerate(moves):
        stone = 1 if i % 2 == 0 else -1
        if lane == "gravity_connect4":  # a move is a column; row 0 fills first
            row = next(r for r in range(6) if b[r * 7 + int(m)] == 0)
            b[row * 7 + int(m)] = stone
        else:
            b[int(m)] = stone
    return b


def requests_for(lane: str, moves: list, ply: int, seed: int) -> list[tuple[str, dict]]:
    ctrl = "quartz_prod" if ply % 2 == 0 else "fixed"
    base = {
        "cmd": "move",
        "game": lane,
        "controller_mode": ctrl,
        "seed": seed,
        "include_visit_probs": True,
    }
    out = [
        ("history_vclock_iters", {**base, "moves": moves, "iters": 64}),
        (
            "history_explicit_vclock",
            {
                **base,
                "moves": moves,
                "budget_us": 8000,
                "hard_budget": True,
                "virtual_clock_blocks": 6,
                "virtual_clock_step_ns": 500000,
            },
        ),
    ]
    if lane in BOARD_SIZE:
        player = 1 if len(moves) % 2 == 0 else -1
        out.append(
            (
                "board_player_vclock",
                {
                    **base,
                    "board": board_from_moves(lane, moves),
                    "player": player,
                    "iters": 64,
                },
            )
        )
    return out


def project(resp: dict) -> dict:
    return {k: resp.get(k) for k in KEYS}


def main() -> None:
    out_path = Path(sys.argv[1])
    bins = [a.split("=", 1) for a in sys.argv[2:]]
    names = [n for n, _ in bins]
    shas = {n: hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in bins}
    t0 = time.time()
    report = {
        "binaries": {n: {"path": p, "sha256": shas[n]} for n, p in bins},
        "lanes": {},
    }
    mism_total = compared = 0
    for li, lane in enumerate(LANES):
        servers = {n: Server(p) for n, p in bins}
        try:
            ops = {
                n: s.send(
                    {
                        "cmd": "sample_openings",
                        "lane": lane,
                        "n_pairs": OPENINGS,
                        "seed": 1101500 + li,
                    }
                )
                for n, s in servers.items()
            }
            openings_equal = all(ops[n] == ops[names[0]] for n in names)
            lane_rep = {
                "openings_identical": openings_equal,
                "requests": 0,
                "mismatches": [],
                "by_style": {},
            }
            for oi, op in enumerate(ops[names[0]]["openings"]):
                moves = list(op["moves"])
                for ply in range(PLIES):
                    seed = 110000 + li * 1000 + oi * 50 + ply
                    advance = None
                    for style, req in requests_for(lane, moves, ply, seed):
                        resps = {n: project(s.send(req)) for n, s in servers.items()}
                        ref = resps[names[0]]
                        lane_rep["requests"] += 1
                        lane_rep["by_style"][style] = (
                            lane_rep["by_style"].get(style, 0) + 1
                        )
                        compared += 1
                        for n in names[1:]:
                            if resps[n] != ref:
                                mism_total += 1
                                diff = sorted(k for k in KEYS if resps[n][k] != ref[k])
                                lane_rep["mismatches"].append(
                                    {
                                        "opening": oi,
                                        "ply": ply,
                                        "style": style,
                                        "binary": n,
                                        "fields": diff,
                                    }
                                )
                        if style == "history_vclock_iters":
                            advance = ref
                    if (
                        advance is None
                        or advance.get("error_code")
                        or advance.get("move") is None
                    ):
                        break
                    moves.append(
                        advance["move_str"]
                        if lane == "chess"
                        else int(advance["chosen_idx"])
                    )
                    if len(moves) >= (BOARD_SIZE.get(lane, 10_000)):
                        break
            report["lanes"][lane] = lane_rep
            print(
                lane,
                "requests",
                lane_rep["requests"],
                "mismatches",
                len(lane_rep["mismatches"]),
                "openings_identical",
                openings_equal,
                flush=True,
            )
        finally:
            for s in servers.values():
                s.close()
    report["summary"] = {
        "requests_per_binary": compared,
        "mismatches": mism_total,
        "binaries_compared": names,
        "wall_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
