"""Origin174 C04 parity, TT invalidation/eviction, rollback, and legacy isolation tests."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(
    os.environ.get(
        "QUARTZ174_BIN",
        "/home/cosmosapjw/quantum/research/quartz_origin174_production_run/target/release/mcts_demo",
    )
)


def _run_server_cmds(
    cmds: list[dict], env_extra: dict[str, str] | None = None
) -> tuple[list[dict], str]:
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if env_extra:
        env.update(env_extra)
    inp = "\n".join(json.dumps(c, separators=(",", ":")) for c in cmds) + "\n"
    p = subprocess.run(
        [str(BIN), "--server"],
        input=inp,
        text=True,
        capture_output=True,
        env=env,
        timeout=90,
        check=True,
    )
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    return lines, p.stderr


def test_c04_cpu_virtual_clock_parity_across_all_9_lanes_and_warm_tt():
    """Verify exact VirtualClock174 decision/trace parity between --server and --coevol166 parity_move
    across all 9 lanes (cold + warm 2-step sequence) without requiring GPU allocation."""
    lanes = [
        "tictactoe",
        "othello6",
        "othello8",
        "gravity_connect4",
        "hex5",
        "chess",
        "gomoku7",
        "gomoku15_omok",
        "go9_cn",
    ]
    for idx, lane in enumerate(lanes):
        seed = 1749900 + idx
        # First query ply 0, then ply 1 (warm TT)
        res0, _ = _run_server_cmds(
            [
                {"cmd": "configure_prod", "clear_cache": True},
                {
                    "cmd": "move",
                    "game": lane,
                    "moves": [],
                    "controller_mode": "quartz_prod",
                    "budget_us": 5000,
                    "hard_budget": True,
                    "seed": seed,
                    "virtual_clock_blocks": 2,
                    "virtual_clock_step_ns": 500_000,
                    "include_visit_probs": True,
                },
            ]
        )
        m0 = res0[1]
        assert (
            "move" in m0 and m0["search_path"] == "coevol166::run_coevol_search_ex"
        ), m0
        m0_idx = int(m0["chosen_idx"])
        m0_tok = m0["move_str"] if lane == "chess" else m0_idx

        seq_srv, _ = _run_server_cmds(
            [
                {"cmd": "configure_prod", "clear_cache": True},
                {
                    "cmd": "move",
                    "game": lane,
                    "moves": [],
                    "controller_mode": "quartz_prod",
                    "budget_us": 5000,
                    "hard_budget": True,
                    "seed": seed,
                    "virtual_clock_blocks": 2,
                    "virtual_clock_step_ns": 500_000,
                    "include_visit_probs": True,
                },
                {
                    "cmd": "move",
                    "game": lane,
                    "moves": [m0_tok],
                    "controller_mode": "quartz_prod",
                    "budget_us": 5000,
                    "hard_budget": True,
                    "seed": seed,
                    "virtual_clock_blocks": 2,
                    "virtual_clock_step_ns": 500_000,
                    "include_visit_probs": True,
                },
            ]
        )
        raw_cli = subprocess.check_output(
            [
                str(BIN),
                "--coevol166",
                "parity_move",
                lane,
                "quartz_prod",
                str(seed),
                "5000",
                "2",
                "500000",
                "0",
                f"-;{m0_idx}",
                "none",
                "stat",
            ],
            text=True,
            timeout=60,
        )
        seq_cli = json.loads(raw_cli)
        assert len(seq_cli) == 2
        for sr, cr in zip(seq_srv[1:], seq_cli):
            assert int(sr["chosen_idx"]) == int(cr["move"]), (lane, sr, cr)
            assert int(sr["blocks"]) == int(cr["blocks"]), (lane, sr, cr)
            assert int(sr["sims_total"]) == int(cr["sims_total"]), (lane, sr, cr)
            assert abs(float(sr["fpu_reduction"]) - float(cr["fpu_reduction"])) <= 1e-6
            assert abs(float(sr["root_value"]) - float(cr["root_value"])) <= 1e-6


def test_c04_tt_rollback_and_4mib_cap_eviction_and_baseline_isolation():
    # 1. QUARTZ163_TT_REUSE=0 rollback -> strictly 0 B peak TT pool
    cmds = [
        {
            "cmd": "move",
            "game": "chess",
            "moves": [],
            "controller_mode": "quartz_prod",
            "iters": 16,
        }
        for _ in range(10)
    ] + [{"cmd": "tt_stats"}]
    out_rb, _ = _run_server_cmds(
        cmds, env_extra={"QUARTZ163_TT_REUSE": "0", "QUARTZ173_PROD": "1"}
    )
    tt_rb = out_rb[-1]
    assert (
        tt_rb["peak_bytes"] == 0 and tt_rb["live_bytes"] == 0 and tt_rb["puts"] == 0
    ), tt_rb

    # 2. Live 4 MiB TT pool cap -> cap_evicts > 0 and peak <= 4 MiB
    cap_cmds = []
    for i in range(60):
        g = ("chess", "gomoku15_free", "go9_cn")[i % 3]
        cap_cmds.append(
            {
                "cmd": "move",
                "game": g,
                "moves": [],
                "controller_mode": "quartz_prod",
                "iters": 32,
            }
        )
    cap_cmds.append({"cmd": "tt_stats"})
    out_cap, _ = _run_server_cmds(
        cap_cmds, env_extra={"QUARTZ164_TT_POOL_CAP_MIB": "4", "QUARTZ173_PROD": "1"}
    )
    tt_cap = out_cap[-1]
    assert tt_cap["cap_evicts"] > 0 and tt_cap["peak_bytes"] <= 4 * 1024 * 1024, tt_cap

    # 3. Baseline mode remains strictly isolated from coevol166 prod dispatch
    out_base, _ = _run_server_cmds(
        [
            {
                "cmd": "move",
                "game": "tictactoe",
                "board": [1, 1, 0, -1, -1, 0, 0, 0, 0],
                "player": 1,
                "controller_mode": "baseline",
                "iters": 16,
            }
        ]
    )
    assert out_base[0]["search_path"] == "mcts_server::baseline_isolated"
    assert out_base[0]["move"] == 2
