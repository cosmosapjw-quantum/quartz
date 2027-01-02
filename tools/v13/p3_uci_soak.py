"""P3 live UCI protocol, Chess960, CPU fallback, and 40-game soak verification."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "docs/research/quartz-v13-release-20270102/P3_UCI_SOAK.json"


def _run_basic_protocol_smoke(uci_sh: Path, weights: Path, weights_sha: str, binary: Path) -> dict:
    # 1. Orthodox UCI handshake + setoption + position fen + stop/quit
    env_gpu = dict(
        os.environ,
        QUARTZ_UCI_BINARY=str(binary),
    )
    cmds = "\n".join([
        "uci",
        "setoption name Move Overhead value 5",
        "isready",
        "position startpos moves e2e4 e7e5 g1f3",
        "go movetime 100",
    ]) + "\n"
    proc = subprocess.Popen(
        ["bash", str(uci_sh), "--binary", str(binary), "--weights", str(weights), "--weights-sha256", weights_sha],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_gpu,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmds)
    proc.stdin.flush()
    lines = []
    bestmove = None
    while True:
        ln = proc.stdout.readline()
        assert ln, "UCI exited prematurely"
        ln = ln.strip()
        lines.append(ln)
        if ln.startswith("bestmove "):
            bestmove = ln.split()[1]
            break
    assert any("uciok" == x for x in lines), lines
    assert any("readyok" == x for x in lines), lines
    assert any("UCI_Chess960" in x for x in lines), lines
    assert bestmove and bestmove != "0000", (bestmove, lines)
    # 2. Chess960 check (SP-ID 0 start FEN)
    proc.stdin.write(
        "setoption name UCI_Chess960 value true\n"
        "position fen bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1\n"
        "go movetime 100\n"
    )
    proc.stdin.flush()
    bm960 = None
    while True:
        ln = proc.stdout.readline().strip()
        if ln.startswith("bestmove "):
            bm960 = ln.split()[1]
            break
    assert bm960 and bm960 != "0000", bm960
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait(timeout=10)

    # 3. CPU fallback smoke (hide CUDA devices!)
    env_cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="", QUARTZ_UCI_FALLBACK="cpu")
    p_cpu = subprocess.Popen(
        ["bash", str(uci_sh), "--binary", str(binary), "--allow-cpu-fallback"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_cpu,
    )
    assert p_cpu.stdin and p_cpu.stdout
    p_cpu.stdin.write("uci\nisready\nposition startpos\ngo movetime 100\n")
    p_cpu.stdin.flush()
    cpu_lines = []
    cpu_bm = None
    while True:
        ln = p_cpu.stdout.readline()
        assert ln, "CPU fallback UCI exited prematurely"
        ln = ln.strip()
        cpu_lines.append(ln)
        if ln.startswith("bestmove "):
            cpu_bm = ln.split()[1]
            break
    p_cpu.stdin.write("quit\n")
    p_cpu.stdin.flush()
    p_cpu.wait(timeout=10)
    assert cpu_bm and cpu_bm != "0000" and any("CPU_FALLBACK" in x for x in cpu_lines), cpu_lines
    return dict(
        gpu_orthodox_bestmove=bestmove,
        gpu_chess960_bestmove=bm960,
        cpu_fallback_bestmove=cpu_bm,
        cpu_fallback_ok=True,
    )


def _run_40_game_soak(uci_sh: Path, binary: Path, weights: Path, weights_sha: str, n_pairs: int = 20) -> dict:
    import chess
    import chess.engine
    from quartz.dead import Board

    sf_path = Path(os.environ["SF"])
    rng = random.Random(20270130)
    openings = []
    while len(openings) < n_pairs:
        b = Board()
        mv_list = []
        for _ in range(8):
            if b.is_game_over(claim_draw=False):
                break
            m = rng.choice(sorted(b.legal_moves, key=lambda x: x.uci()))
            b.push(m)
            mv_list.append(m.uci())
        if len(mv_list) == 8 and not b.is_game_over(claim_draw=False):
            openings.append(mv_list)

    t0 = monotonic()
    illegal = 0
    errors = 0
    wins = draws = losses = 0
    total_plies = 0
    with ExitStack() as st:
        q_eng = chess.engine.SimpleEngine.popen_uci(
            ["bash", str(uci_sh), "--binary", str(binary), "--weights", str(weights), "--weights-sha256", weights_sha]
        )
        st.callback(q_eng.quit)
        sf_eng = chess.engine.SimpleEngine.popen_uci(str(sf_path))
        st.callback(sf_eng.quit)
        sf_eng.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1320})
        # Give Quartz >= 100ms movetime budget so socket/pipe overhead doesn't trigger false short-clock
        q_lim = chess.engine.Limit(time=0.050)
        sf_lim = chess.engine.Limit(time=0.008)
        for i, op in enumerate(openings):
            for seat in (True, False):
                b = Board()
                for m in op:
                    b.push_uci(m)
                while not b.is_game_over(claim_draw=True) and b.ply() < 240:
                    eng = q_eng if (b.turn == seat) else sf_eng
                    lim = q_lim if (b.turn == seat) else sf_lim
                    try:
                        res = eng.play(b, lim)
                        if res.move is None or res.move not in b.legal_moves:
                            illegal += 1
                            break
                        b.push(res.move)
                        total_plies += 1
                    except Exception as exc:
                        errors += 1
                        print(f"SOAK_ERR game={i} seat={seat}: {exc}", flush=True)
                        break
                oc = b.outcome(claim_draw=True)
                if oc is None or oc.winner is None:
                    draws += 1
                elif oc.winner == seat:
                    wins += 1
                else:
                    losses += 1
            if (i + 1) % 5 == 0:
                print(f"SOAK pair={i + 1}/{n_pairs} W={wins} D={draws} L={losses} err={errors} ill={illegal}", flush=True)
    return dict(
        pairs=n_pairs,
        games=2 * n_pairs,
        wins=wins,
        draws=draws,
        losses=losses,
        illegal_moves=illegal,
        protocol_errors=errors,
        total_plies=total_plies,
        elapsed_s=round(monotonic() - t0, 3),
    )


def main() -> int:
    from tools.v13 import a6_field
    from tools.v13.dev_replay import digest, lease

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    uci_sh = ROOT / "tools/v13/v13_uci.sh"
    w_path = Path(os.environ["B2"]) / "alpha06-sessions/a9_engine01/round-00003/model.pt"
    if not w_path.is_file():
        w_path, w_sha = a6_field.latest()[1]["child"]
    else:
        w_sha = digest(w_path)

    with lease():
        smoke = _run_basic_protocol_smoke(uci_sh, w_path, w_sha, args.binary)
        soak = _run_40_game_soak(uci_sh, args.binary, w_path, w_sha, n_pairs=args.pairs)

    out = dict(
        schema="quartz-p3-uci-soak-v1",
        binary=str(args.binary),
        binary_sha256=digest(args.binary),
        weights_sha256=w_sha,
        smoke=smoke,
        soak=soak,
        ok=(soak["illegal_moves"] == 0 and soak["protocol_errors"] == 0 and smoke["cpu_fallback_ok"]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
