#!/usr/bin/env python3
"""Origin164 R06 probe: inventory, SHA-256 verification, and 1-command smoke test of all 8
heterogeneous external game engines/oracles across all 6 families in EXT_RUNTIME.

Strictly segregated from native G1-G7 gate criteria (diagnostic_only=True).
Writes RUN/probe164/HETERO_INVENTORY164.json.
"""

import subprocess
import time
from pathlib import Path

import engine164 as E

RT = E.EXT_RUNTIME
ENGINES = {
    "stockfish": dict(
        families=["chess"],
        lanes=["chess", "chess960"],
        protocol="UCI",
        path=RT / "stockfish/stockfish",
        role="external_alpha_beta_nnue_engine",
    ),
    "pons": dict(
        families=["connect4"],
        lanes=["gravity_connect4"],
        protocol="CLI_exact_solver",
        path=RT / "pons/c4solver",
        extra=[RT / "pons/7x6_small.book"],
        role="exact_game_theoretic_minimax_oracle",
    ),
    "gnugo": dict(
        families=["go"],
        lanes=[
            "go5_cn",
            "go9_cn",
            "go9_jp",
            "go13_cn",
            "go13_jp",
            "go19_cn",
            "go19_jp",
        ],
        protocol="GTP",
        path=RT / "gnugo/gnugo",
        role="external_classical_go_engine",
    ),
    "mohex": dict(
        families=["hex"],
        lanes=["hex5"],
        protocol="GTP",
        path=RT / "mohex/mohex",
        role="external_mcts_virtual_connection_hex_engine",
    ),
    "rapfi_search": dict(
        families=["gomoku"],
        lanes=["gomoku9", "gomoku15_free", "gomoku15_std", "gomoku15_renju", "rapfi15"],
        protocol="Gomocup_Piskvork",
        path=RT / "rapfi_search/pbrain-rapfi-linux-clang-avx2",
        extra=[
            RT / "rapfi_search/config.toml",
            RT / "rapfi_search/mix9svqfreestyle_bsmix.bin.lz4",
            RT / "rapfi_search/mix9svqstandard_bs15.bin.lz4",
            RT / "rapfi_search/mix9svqrenju_bs15_black.bin.lz4",
            RT / "rapfi_search/mix9svqrenju_bs15_white.bin.lz4",
        ],
        role="external_alpha_beta_nnue_gomoku_engine",
    ),
    "rapfi_nnue": dict(
        families=["gomoku"],
        lanes=["gomoku15_free", "rapfi15"],
        protocol="Gomocup_Piskvork_policy",
        path=RT / "rapfi_nnue/pbrain-rapfi",
        extra=[RT / "rapfi_nnue/mix9svqfreestyle_bsmix.bin.lz4"],
        role="external_nnue_policy_evaluator",
    ),
    "nn7": dict(
        families=["gomoku"],
        lanes=["gomoku7"],
        protocol="PyTorch_specialist_checkpoint",
        path=RT / "nn7/NN7_X1.pt",
        role="specialist_7x7_gomoku_neural_evaluator",
    ),
    "open_spiel": dict(
        families=["tictactoe"],
        lanes=["tictactoe"],
        protocol="Python_pyspiel_exact_minimax",
        path=RT / "open_spiel/venv",
        role="external_reference_rules_and_exact_minimax_oracle",
    ),
}


def smoke_test(name, cfg):
    p = cfg["path"]
    if name == "stockfish":
        r = subprocess.run(
            [str(p)],
            input="uci\nisready\nquit\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        return "uciok" in r.stdout and "readyok" in r.stdout, r.stdout.splitlines()[
            0
        ] if r.stdout else ""
    if name == "pons":
        r = subprocess.run(
            [str(p), "-b", str(RT / "pons/7x6_small.book"), "-a"],
            input="444\n",
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        out = r.stdout.strip()
        return bool(out and len(out.split()) >= 7), out[:80]
    if name == "gnugo":
        r = subprocess.run(
            [str(p), "--mode", "gtp", "--level", "1"],
            input="name\nversion\nquit\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        return "GNU Go" in r.stdout, r.stdout.strip().replace("\n", " | ")[:80]
    if name == "mohex":
        r = subprocess.run(
            [str(p)],
            input="name\nversion\nquit\n",
            text=True,
            capture_output=True,
            timeout=10,
            cwd=str(RT / "mohex"),
            check=True,
        )
        return "MoHex" in r.stdout or "=" in r.stdout, r.stdout.strip().replace(
            "\n", " | "
        )[:80]
    if name == "rapfi_search":
        r = subprocess.run(
            [str(p)],
            input="START 15\nABOUT\nEND\n",
            text=True,
            capture_output=True,
            timeout=15,
            cwd=str(RT / "rapfi_search"),
            check=True,
        )
        return "OK" in r.stdout, r.stdout.strip().replace("\n", " | ")[:80]
    if name == "rapfi_nnue":
        r = subprocess.run(
            [str(p)],
            input="START 15\nABOUT\nEND\n",
            text=True,
            capture_output=True,
            timeout=15,
            cwd=str(RT / "rapfi_nnue"),
            check=True,
        )
        return (
            "OK" in r.stdout or "name=" in r.stdout.lower(),
            r.stdout.strip().replace("\n", " | ")[:80],
        )
    if name == "nn7":
        gpy = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"
        r = subprocess.run(
            [
                gpy,
                "-c",
                f"import torch; ck=torch.load('{p}', map_location='cpu', weights_only=False); print(type(ck).__name__, len(ck) if hasattr(ck,'__len__') else 0)",
            ],
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        return True, r.stdout.strip()[:80]
    if name == "open_spiel":
        sp_lib = list((p / "lib").glob("python*/site-packages"))
        assert sp_lib
        cpy = "/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python"
        r = subprocess.run(
            [
                cpy,
                "-c",
                f"import sys; sys.path.insert(0,'{sp_lib[0]}'); import pyspiel; g=pyspiel.load_game('tic_tac_toe'); print(g.get_type().short_name, g.num_distinct_actions())",
            ],
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        return "tic_tac_toe" in r.stdout, r.stdout.strip()[:80]
    raise ValueError(name)


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    inv = {}
    covered_fams = set()
    for name, cfg in ENGINES.items():
        p = cfg["path"]
        assert p.exists(), p
        ok, banner = smoke_test(name, cfg)
        assert ok, (name, banner)
        extras = {
            str(ep.name): dict(sha256=E.sha(ep), bytes=ep.stat().st_size)
            for ep in cfg.get("extra", [])
        }
        entry = dict(
            families=cfg["families"],
            lanes=cfg["lanes"],
            protocol=cfg["protocol"],
            role=cfg["role"],
            path=str(p),
            sha256=E.sha(p) if p.is_file() else "directory_venv",
            bytes=p.stat().st_size if p.is_file() else 0,
            extras=extras,
            smoke_ok=ok,
            smoke_banner=banner,
        )
        inv[name] = entry
        covered_fams.update(cfg["families"])
        print(f"HETERO164 {name:13s} ok={ok} banner={banner}", flush=True)
    assert covered_fams == set(E.FAMILIES), covered_fams
    res = dict(
        schema="origin164_hetero_inventory/v1",
        engine_count=len(inv),
        families_covered=sorted(covered_fams),
        segregation_policy="diagnostic_only=True; strictly excluded from native equal-CPU G1-G7 gate criteria",
        engines=inv,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe164" / "HETERO_INVENTORY164.json", res)
    print("HETERO_INVENTORY164_OK", len(inv), sorted(covered_fams), flush=True)


if __name__ == "__main__":
    main()
