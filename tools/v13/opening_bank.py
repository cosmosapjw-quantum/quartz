#!/usr/bin/env python3
"""QUARTZ v1.3 Disjoint Sealed Opening Bank Generator (Dev / Pilot / V01-Search / G01-P8 / G02 / G03).

Separate seed namespaces per role and k, with explicit conditional finite support.
History orbits are checked against every preceding bank and G01 schedule.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.opening_contract import (  # noqa: E402
    LANES,
    FINITE,
    ROLES,
    exposures,
    identifier,
    orbit,
    validate_pool,
)

ALL_LANES = LANES


def _pick(lane, need, depth, role, k, legal, used):
    rng = random.Random(f"v13/openings/{k}/{lane}/{role}")
    if lane in FINITE:
        # Enumerate the entire predeclared support. No stochastic fallback.
        states = [[]]
        for _ in range(depth):
            states = [prefix + [a] for prefix in states for a in legal(lane, prefix)]
        support = [x for x in states if legal(lane, x)]
        if not support:
            raise ValueError("empty finite pool")
        if role == "g01_p8":
            chosen = support
        elif role == "g02_league":
            chosen = rng.sample(support, need)
        else:
            chosen = rng.choices(support, k=need)
        support_size = len(support)
    else:
        chosen = []
        for _ in range(20 * need):
            moves = []
            for _ in range(depth):
                options = legal(lane, moves)
                if not options:
                    break
                moves.append(rng.choice(options))
            key = orbit(lane, moves)
            if len(moves) != depth or key in used or not legal(lane, moves):
                continue
            used.add(key)
            chosen.append(moves)
            if len(chosen) == need:
                break
        if len(chosen) != need:
            raise ValueError(
                f"insufficient unseen support {lane}/{role}: {len(chosen)} < {need}"
            )
        support_size = len(chosen)
    ops = [
        dict(
            moves=m,
            open_plies=len(m),
            pair_id=i,
            next_player=(-1) ** len(m),
            opening_hash=identifier(lane, m),
        )
        for i, m in enumerate(chosen)
    ]
    return ops, dict(
        support=support_size,
        depth=depth,
        conditional=lane in FINITE,
        unique_distinct_in_role=len({o["opening_hash"] for o in ops}),
        cycled=False,
    )


def build_bank(
    bin_path: Path,
    out_path: Path,
    *,
    g01_count_per_lane: int = 800,
    confirm_k: int = 1,
    prev_bank_paths: list[Path] | None = None,
    prev_v01_bank_paths: list[Path] | None = None,
    prev_exposed_schedules: list[Path] | None = None,
) -> dict:
    if out_path.exists() or confirm_k < 1 or g01_count_per_lane < 1:
        raise ValueError("fresh bank and positive k/count required")
    raw = out_path.parent
    extra = [
        *(prev_bank_paths or []),
        *(prev_v01_bank_paths or []),
        *(prev_exposed_schedules or []),
    ]
    prior, inputs = exposures(raw, out_path, extra)
    sizes = dict(
        dev_pilot=64,
        v01_search=192,
        g01_p8=g01_count_per_lane,
        g03_thesis=128,
        g02_league=32,
    )
    bank = {role: {} for role in ROLES}
    audit = {}
    proc = subprocess.Popen(
        [str(bin_path), "--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, QUARTZ_V12_RULES_PROBE="1", RAYON_NUM_THREADS="1"),
    )

    def legal(lane, moves):
        proc.stdin.write(
            json.dumps(
                dict(cmd="move", game=lane, moves=moves, diagnostic_legal_only=True)
            )
            + "\n"
        )
        proc.stdin.flush()
        r = json.loads(proc.stdout.readline())
        if r.get("error_code") == "terminal_state":
            return []
        return [name if lane == "chess" else idx for idx, (_, name) in r["actions"]]

    try:
        for lane in LANES:
            used = set(prior[lane])
            audit[lane] = dict(finite_small_pool=lane in FINITE, roles={})
            for role, need in sizes.items():
                depth = 4 if lane not in FINITE or role == "g02_league" else 2
                if lane == "tictactoe":
                    depth -= 1
                ops, detail = _pick(lane, need, depth, role, confirm_k, legal, used)
                bank[role][lane] = ops
                audit[lane]["roles"][role] = detail
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    validate_pool(bank, prior)
    intersections = {
        l: len(
            {o["opening_hash"] for o in bank["v01_search"][l]}
            & {o["opening_hash"] for o in bank["g01_p8"][l]}
        )
        for l in LANES
    }
    obj = dict(
        schema="quartz_v13_opening_bank/2",
        k=confirm_k,
        exposure_inputs=inputs,
        audit=audit,
        v01_vs_g01_intersection=intersections,
        bank=bank,
    )
    with out_path.open("x") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")
    return dict(
        path=str(out_path),
        sha256=hashlib.sha256(out_path.read_bytes()).hexdigest(),
        audit=audit,
        v01_vs_g01_intersection=intersections,
    )


if __name__ == "__main__":
    bp = Path(sys.argv[1])
    op = Path(sys.argv[2])
    cnt = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    res = build_bank(bp, op, g01_count_per_lane=cnt)
    print(
        json.dumps(
            {"sha256": res["sha256"], "intersections": res["v01_vs_g01_intersection"]}
        )
    )
