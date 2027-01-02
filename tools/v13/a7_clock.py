"""Measure clocked subprocess responses, including position + go + pipe latency.

No contact with online players. This is a local protocol probe, not a game
sample or Elo evidence. Select --gpu explicitly to use the workstation launcher.
"""

import argparse
import json
import re
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns
from .a7_uci import position, clock, _check
from .dev_cost import digest


def adjudicate(board, hard, elapsed, mate_line=()):
    """Forfeit tests on a flagged seat. Never infer mate reachability from material."""
    _check(
        type(elapsed) is int
        and elapsed >= 0
        and (hard is None or type(hard) is int and hard >= 0),
        "clock reading",
    )
    outcome = board.outcome(claim_draw=False)
    if outcome:
        return outcome.termination.name
    if hard is None or elapsed < hard:
        return "IN_TIME"
    if board.has_insufficient_material(not board.turn):
        return "FLAG_DRAW"
    if not mate_line:
        return "FLAG_NEEDS_ARBITER"
    probe = board.copy()
    for token in mate_line:
        _check(
            not probe.is_game_over() and token in {m.uci() for m in probe.legal_moves},
            "invalid mate witness",
        )
        probe.push_uci(token)
    _check(probe.is_checkmate() and probe.turn == board.turn, "wrong mate witness")
    return "FLAG_LOSS"


def run(gpu=False, launcher: str | None = None):
    if gpu:
        launcher_path = Path(launcher) if launcher else Path(__file__).with_name("a7_uci.sh")
        command = ["bash", str(launcher_path)]
    else:
        launcher_path = None
        command = [sys.executable, "-B", "-u", "-m", "tools.v13.a7_clock", "--mock-worker"]
    cycle = "g1f3 g8f6 f3g1 f6g8 "
    probes = [
        (
            "normal",
            "",
            "wtime 60000 btime 60000 winc 1000 binc 1000 movestogo 20",
            False,
        ),
        ("black", "e2e4", "wtime 0 btime 60000", False),
        ("mate", "f2f3 e7e5 g2g4", "movetime 1000", False),
        ("stop", "e2e4 e7e5", "movetime 1000", True),
        ("claimable", cycle * 2, "movetime 1000", False),
        ("automatic", cycle * 4, "movetime 1000", False),
        ("short", "", "movetime 8", False),
        ("expired", "", "wtime 0 btime 60000 winc 9999", False),
    ]
    transcript = []
    rows = []
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as worker:

        def exchange(commands, expected):
            transcript.extend(["> " + c for c in commands])
            start = monotonic_ns()
            worker.stdin.write("\n".join(commands) + "\n")
            worker.stdin.flush()
            lines = []
            for line in worker.stdout:
                elapsed = monotonic_ns() - start
                text = line.rstrip()
                transcript.append(text)
                lines.append(text)
                _check(
                    not text.startswith(("info string fatal", "info string error")),
                    "worker rejected input",
                )
                if text.startswith(expected):
                    return lines, elapsed
                _check(not text.startswith("bestmove"), "stale reply")
            raise ValueError("unexpected engine EOF")

        try:
            exchange(["uci"], "uciok")
            ready, warmup = exchange(["ucinewgame", "isready"], "readyok")
            if gpu:
                _check(
                    any(s.startswith("info string model ") for s in ready),
                    "no neural identity",
                )
            for name, history, limit, stop in probes:
                tokens = "startpos" + (" moves " + history.strip() if history else "")
                b = position(tokens.split())
                hard, share = clock(limit.split(), b.turn)
                commands = ["position " + tokens, "go " + limit] + (
                    ["stop", "stop"] if stop else []
                )
                lines, elapsed = exchange(commands, "bestmove ")
                move = lines[-1].split()[1]
                witness = "f2f3 e7e5 g2g4 d8h4".split() if not history else ()
                state = adjudicate(b, hard, elapsed, witness)
                _check(
                    move == "0000"
                    if name in ("automatic", "expired")
                    else move in {m.uci() for m in b.legal_moves},
                    "bad reply",
                )
                if name == "mate":
                    _check(move == "d8h4", "missed mate")
                if name == "expired":
                    _check(
                        state == "FLAG_LOSS" and any("flag_fall" in x for x in lines),
                        "lost forfeit",
                    )
                if name == "automatic":
                    _check(state == "FIVEFOLD_REPETITION", "lost terminal")
                rows.append(
                    dict(
                        case=name,
                        gui_ns=elapsed,
                        hard_ns=hard,
                        share_ns=share,
                        move=move,
                        clock_result=state,
                        late=elapsed >= hard,
                        emergency=any("emergency" in s for s in lines),
                        backend_reply=gpu
                        and any(s.startswith("info string clock ") for s in lines),
                        searched=gpu
                        and any(re.search(r" sims [1-9][0-9]* ", s) for s in lines),
                    )
                )
                exchange(["ucinewgame", "isready"], "readyok")
        finally:
            if worker.poll() is None:
                worker.stdin.write("quit\n")
                worker.stdin.flush()
        _check(
            worker.wait(timeout=30) == 0 and not worker.stdout.read().strip(),
            "engine shutdown",
        )
    _check(
        sum(s.startswith("bestmove ") for s in transcript) == len(probes),
        "unpaired reply",
    )
    return dict(
        backend="CUDA" if gpu else "mock",
        launcher=str(launcher_path) if launcher_path else "mock",
        launcher_sha256=digest(launcher_path) if launcher_path else None,
        warmup_ns=warmup,
        source=digest(Path(__file__).with_name("a7_uci.py")),
        rows=rows,
        transcript=transcript,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true")
    mode.add_argument("--mock-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--launcher", type=str, default=None)
    args = parser.parse_args()
    if args.mock_worker:
        from .a7_uci import serve

        class Mock:
            identity = "CPU mock"

            def reset(self):
                pass

            def search(self, b, kind):
                moves = {m.uci() for m in b.legal_moves}
                return "d8h4" if "d8h4" in moves else min(moves), "mock " + kind

        serve(sys.stdin, sys.stdout, Mock)
    else:
        print(json.dumps(run(args.gpu, launcher=args.launcher), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
