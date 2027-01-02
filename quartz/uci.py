"""Production UCI interface for QUARTZ v1.3.0 (orthodox Chess & Chess960).

Supports:
- ``uci``, ``isready``, ``ucinewgame``, ``stop``, ``quit``, ``ponderhit``
- ``setoption name UCI_Chess960 value true|false``
- ``setoption name Move Overhead value <ms>`` (clamped to [0, 5000])
- ``position startpos [moves ...]`` and ``position fen <FEN> [moves ...]``
- ``go wtime/btime/winc/binc/movestogo/movetime/infinite`` with async ``stop``
- Explicit GPU -> CPU fallback when ``--allow-cpu-fallback`` or
  ``QUARTZ_UCI_FALLBACK=cpu`` is configured and CUDA is unavailable.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
from threading import Event, RLock, Timer
from time import monotonic_ns
from typing import Any

BUDGET_NS = 8_000_000
RESERVE_NS = 1_250_000
MAX_PLIES = 150 * (16 * 6 + 30 + 1)
MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def parse_position(words: list[str], *, chess960: bool = False):
    try:
        import chess
        from quartz.dead import Board as DeadChessBoard
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "quartz-uci requires optional extra 'quartz-mcts[uci]' (python-chess, GPL-3.0+)"
        ) from exc

    _check(bool(words), "missing position specifier")
    idx = 0
    if words[0] == "startpos":
        board = DeadChessBoard(chess960=chess960)
        root_fen: str | None = None
        idx = 1
    elif words[0] == "fen":
        _check(len(words) >= 7, "incomplete FEN")
        fen = " ".join(words[1:7])
        board = DeadChessBoard(fen, chess960=chess960)
        _check(board.is_valid(), f"invalid FEN: {fen}")
        root_fen = board.fen(shredder=chess960, en_passant="fen")
        idx = 7
    else:
        raise ValueError(f"unsupported position kind: {words[0]}")

    board.root_fen = root_fen
    if idx < len(words):
        _check(words[idx] == "moves", f"expected 'moves', got '{words[idx]}'")
        moves = words[idx + 1 :]
        _check(len(moves) <= MAX_PLIES, "impossible history length")
        for ply, token in enumerate(moves, 1):
            _check(not board.is_game_over(claim_draw=False), "move after termination")
            _check(bool(MOVE_RE.fullmatch(token)), f"malformed ply {ply}: {token}")
            mv = chess.Move.from_uci(token)
            _check(mv in list(board.legal_moves) and mv.uci() == token, f"illegal ply {ply}: {token}")
            board.push(mv)
    return board


def parse_go_clock(params: list[str], white: bool, *, move_overhead_ms: int = 0) -> tuple[int | None, int | None]:
    """Return ``(hard_flag_ns, time_share_ns)`` relative to ``go`` dispatch."""
    if not params or params == ["infinite"]:
        return None, None
    # Strip standalone boolean tokens (e.g. 'ponder') without altering clock math.
    filtered: list[str] = []
    i = 0
    while i < len(params):
        tok = params[i]
        if tok == "ponder":
            i += 1
            continue
        filtered.append(tok)
        i += 1
    if not filtered or filtered == ["infinite"]:
        return None, None
    _check(len(filtered) % 2 == 0, "missing clock value")
    args: dict[str, int] = {}
    for k, v in zip(filtered[::2], filtered[1::2], strict=True):
        _check(
            k in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "depth", "nodes")
            and k not in args
            and re.fullmatch(r"[0-9]{1,10}", v)
            and int(v) < 2**31,
            f"invalid go option: {k}={v}",
        )
        args[k] = int(v)
    overhead_ns = max(0, min(5000, move_overhead_ms)) * 1_000_000
    if "movetime" in args:
        t = args["movetime"] * 1_000_000
        return t, max(0, t - overhead_ns)
    if "wtime" not in args and "btime" not in args:
        # depth/nodes-only search stays bounded by default virtual/wall 8ms search
        return None, None
    _check({"wtime", "btime"} <= args.keys(), "need both wtime and btime")
    side = "w" if white else "b"
    t = args[side + "time"] * 1_000_000
    inc = args.get(side + "inc", 0) * 1_000_000
    n = args.get("movestogo", 1)
    _check(n >= 1, "invalid movestogo")
    share = min(t, (t + (n - 1) * inc) // n)
    return t, max(0, share - overhead_ns)


@dataclass
class _Turn:
    start: int
    hard: int | None
    share: int | None
    board: Any
    fallback: str
    chess960: bool = False
    infinite: bool = False
    stop_event: Event = field(default_factory=Event)
    computed_move: str | None = None
    computed_info: str | None = None
    timer: Timer | None = None


class _LocalJsonServer:
    """Minimal self-contained unbuffered JSON-line client for ``mcts_demo --server``."""

    def __init__(self, binary_path: Path, *, env: dict[str, str] | None = None):
        self.binary_path = binary_path
        self.env = dict(os.environ)
        if env:
            self.env.update(env)
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = bytearray()
        self._spawn()

    def _spawn(self) -> None:
        self.proc = subprocess.Popen(
            [str(self.binary_path), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=False,
            bufsize=0,
            env=self.env,
        )
        self._buf.clear()

    def _dispose(self) -> None:
        proc = self.proc
        self.proc = None
        self._buf.clear()
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass

    def send(self, req: dict[str, Any], *, timeout_ms: float = 5000.0) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self._dispose()
            self._spawn()
        assert self.proc is not None
        if self.proc.stdin is None or self.proc.stdout is None:
            self._dispose()
            raise RuntimeError("server pipes closed")
        payload = (json.dumps(req) + "\n").encode("utf-8")
        try:
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
        except OSError as exc:
            self._dispose()
            raise RuntimeError(f"server write failed: {exc}") from exc

        fd = self.proc.stdout.fileno()
        deadline_ns = monotonic_ns() + int(max(100.0, timeout_ms) * 1_000_000)
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                raw_line = bytes(self._buf[:nl])
                del self._buf[: nl + 1]
                try:
                    return {"response": json.loads(raw_line.decode("utf-8"))}
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._dispose()
                    raise RuntimeError(f"invalid server JSON line: {exc}") from exc
            rem_ns = deadline_ns - monotonic_ns()
            if rem_ns <= 0:
                self._dispose()
                raise RuntimeError(f"server timed out after {timeout_ms}ms")
            ready, _, _ = select.select([fd], [], [], rem_ns / 1e9)
            if not ready:
                self._dispose()
                raise RuntimeError(f"server timed out after {timeout_ms}ms")
            try:
                chunk = os.read(fd, 65536)
            except OSError as exc:
                self._dispose()
                raise RuntimeError(f"server read failed: {exc}") from exc
            if not chunk:
                self._dispose()
                raise RuntimeError("server closed unexpectedly (EOF)")
            self._buf.extend(chunk)

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        self._buf.clear()
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write(b'{"cmd":"quit"}\n')
                proc.stdin.flush()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


class CpuFallbackBackend:
    """Deterministic zero-CUDA fallback using the native Rust MCTS server on CPU."""

    def __init__(self, stack: ExitStack, binary_path: Path):
        self.binary_path = binary_path
        self.srv = _LocalJsonServer(
            binary_path,
            env={"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1", "RAYON_NUM_THREADS": "1"},
        )
        stack.callback(self.srv.close)
        self.identity = f"backend CPU_FALLBACK binary {binary_path.name}"

    def reset(self) -> None:
        reply = self.srv.send(dict(cmd="configure_prod", clear_cache=True))["response"]
        if "error" in reply:
            raise RuntimeError(f"CPU fallback reset failed: {reply['error']}")

    def search(self, board: Any, clock: str, *, chess960: bool = False) -> tuple[str, str]:
        req: dict[str, Any] = dict(
            cmd="move",
            game="chess960" if chess960 else "chess",
            moves=[m.uci() for m in board.move_stack],
            controller_mode="quartz_prod",
            require_evaluator=False,
            include_visit_probs=True,
            budget_us=BUDGET_NS // 1000,
            seed=9300000 + board.ply(),
            claim_draw_policy=True,
            certify_tactical_facts=True,
        )
        root_fen = getattr(board, "root_fen", None)
        if root_fen:
            req["fen"] = root_fen
        if clock == "virtual":
            req.update(budget_scope="search", virtual_clock_blocks=4, virtual_clock_step_ns=500_000)
        else:
            req.update(budget_scope="request", budget_reserve_us=RESERVE_NS // 1000, hard_budget=True)
        res = self.srv.send(req, timeout_ms=5000)
        reply = res["response"]
        if "error" in reply:
            raise RuntimeError(str(reply["error"]))
        token = reply["move_str"]
        fact = reply.get("tactical_fact") or {}
        info = (
            f"backend CPU_FALLBACK clock {clock} blocks {reply.get('blocks', 0)} "
            f"sims {reply.get('sims_total', 0)} fact {fact.get('kind')} claim_draw {fact.get('claim_draw')}"
        )
        return token, info


class GpuNativeBackend:
    """GPU-backed native Rust+CUDA UCI backend (orthodox Chess & Chess960)."""

    def __init__(self, stack: ExitStack, binary_path: Path, weights_path: Path, weights_sha: str):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            from tools.v13 import a6_play as play, a6_uci as base, a7_uci as uci7
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "GPU UCI backend requires QUARTZ worker tree (tools.v13) on PYTHONPATH; "
                "use --allow-cpu-fallback for standalone wheel play"
            ) from exc
        from unittest.mock import patch

        self._base = base
        with patch.object(play, "binary", lambda: binary_path):
            self.native = base.Native(stack, (weights_path, weights_sha))
        self.native.rules = uci7.ChessProbe(self.native.rules)
        self.identity = f"backend CUDA {self.native.identity}"

    def reset(self) -> None:
        self.native.reset()

    def search(self, board: Any, clock: str, *, chess960: bool = False) -> tuple[str, str]:
        from tools.v13 import a6_play as play
        from tools.v13.a6_rules import index

        if chess960 or getattr(board, "root_fen", None) or not board.move_stack:
            lane = "chess960" if chess960 else "chess"
            req: dict[str, Any] = dict(
                cmd="move",
                game=lane,
                moves=[m.uci() for m in board.move_stack],
                controller_mode=play.d.A,
                budget_us=BUDGET_NS // 1000,
                seed=9300000 + board.ply(),
                require_evaluator=True,
                include_visit_probs=True,
                claim_draw_policy=True,
                certify_tactical_facts=True,
            )
            root_fen = getattr(board, "root_fen", None)
            if root_fen:
                req["fen"] = root_fen
            if clock == "virtual":
                req.update(budget_scope="search", virtual_clock_blocks=4, virtual_clock_step_ns=500_000)
            else:
                req.update(budget_scope="request", budget_reserve_us=RESERVE_NS // 1000, hard_budget=True)
            result = play.c.arena.c.c.play.send(self.native.service, req)
            reply = result["response"]
            if "error" in reply:
                raise RuntimeError(str(reply["error"]))
            token = reply["move_str"]
            _check(token in {m.uci() for m in board.legal_moves}, "illegal reply from native server")
        else:
            moves = [m.uci() for m in board.move_stack]
            ids = [index(m) for m in board.move_stack]
            state = self.native.enc.read("chess", ids)
            self._base._check(
                play.c.outcome(board, state) is None and state["player"] == (1 if board.turn else -1),
                "Rust and python disagree on terminal state or side",
            )
            table = self.native.rules.read("chess", moves)
            play.c.legal(board, table, state["legal"])
            req = play.d.request("chess", moves, play.d.A, 9300000 + len(ids), True, clock)
            if clock == "virtual":
                req["virtual_clock_blocks"] = 4
            req["claim_draw_policy"] = True
            req["certify_tactical_facts"] = True
            result = play.c.arena.c.c.play.send(self.native.service, req)
            reply = result["response"]
            token = self._base.check_result(
                board, reply, clock, self.native.model, self.native.observer, play.d.A, table
            )
        fact = reply.get("tactical_fact") or {}
        info = (
            f"backend CUDA clock {clock} blocks {reply.get('blocks', 0)} sims {reply.get('sims_total', 0)} "
            f"rust_client_ns {result['e2e_ns']} deadline_miss {reply.get('request_deadline_miss', 'na')} "
            f"fact {fact.get('kind')} claim_draw {fact.get('claim_draw')}"
        )
        return token, info


class UciSession:
    def __init__(self, output, factory, worker):
        self.output = output
        self.factory = factory
        self.worker = worker
        self.lock = RLock()
        self.board = None
        self.active: _Turn | None = None
        self.engine = None
        self.failure: Exception | None = None
        self.resetting = None
        self.chess960 = False
        self.move_overhead_ms = 0

    def send(self, *lines: str) -> None:
        with self.lock:
            print(*lines, sep="\n", file=self.output, flush=True)

    def ensure(self):
        if self.failure is not None:
            raise RuntimeError("retired engine")
        if self.engine is None:
            self.engine = self.factory()
            self.send("info string " + self.engine.identity)
        return self.engine

    def reset(self) -> None:
        try:
            if self.engine is not None:
                self.engine.reset()
        except Exception as exc:
            self.failure = exc
            raise

    def finish(self, turn: _Turn | None, reason: str, move: str | None = None) -> None:
        with self.lock:
            if turn is None or turn is not self.active:
                return
            self.active = None
            turn.stop_event.set()
            if turn.timer is not None:
                turn.timer.cancel()
            elapsed = monotonic_ns() - turn.start
            late = turn.hard is not None and elapsed >= turn.hard
            if late:
                reason = "flag_fall " + reason
            if move is None and turn.computed_move is not None:
                move = turn.computed_move
                if turn.computed_info:
                    reason = f"{reason} {turn.computed_info}"
            elif move is None:
                reason = "emergency " + reason
                move = turn.fallback
            self.send(
                f"info string {reason} adapter_ns {elapsed} share_ns {turn.share} remaining_ns {turn.hard}",
                f"bestmove {move}",
            )

    def _search(self, turn: _Turn) -> None:
        try:
            with self.lock:
                if self.active is not turn:
                    return
                is960 = turn.chess960
            engine = self.ensure()
            with self.lock:
                if self.active is not turn:
                    return
                if (
                    turn.share is not None
                    and monotonic_ns() - turn.start + BUDGET_NS + RESERVE_NS >= turn.share
                ):
                    self.finish(turn, "short_clock")
                    return
            move, info = engine.search(
                turn.board, "virtual" if turn.share is None else "wall", chess960=is960
            )
            _check(move in {m.uci() for m in turn.board.legal_moves}, f"illegal reply: {move}")
            if turn.infinite:
                with self.lock:
                    if self.active is not turn:
                        return
                    turn.computed_move = move
                    turn.computed_info = info
                turn.stop_event.wait()
                return
            self.finish(turn, info, move)
        except Exception as exc:
            self.failure = exc
            reason = "fatal " + type(exc).__name__ + " " + " ".join(str(exc).split())[:180]
            self.finish(turn, reason, "0000")

    def _setoption(self, params: list[str]) -> None:
        # Format: setoption name <NAME...> [value <VALUE...>]
        if not params or params[0] != "name":
            return
        rest = params[1:]
        if "value" in rest:
            vi = rest.index("value")
            name = " ".join(rest[:vi]).strip().lower()
            val = " ".join(rest[vi + 1 :]).strip()
        else:
            name = " ".join(rest).strip().lower()
            val = ""
        if name == "uci_chess960":
            if val.lower() in ("true", "1"):
                self.chess960 = True
            elif val.lower() in ("false", "0"):
                self.chess960 = False
            else:
                raise ValueError(f"invalid UCI_Chess960 value: {val}")
        elif name == "move overhead":
            iv = int(val)
            _check(0 <= iv <= 5000, f"Move Overhead out of range: {iv}")
            self.move_overhead_ms = iv

    def _go(self, params: list[str]) -> None:
        start = monotonic_ns()
        b = self.board
        _check(b is not None, "missing position")
        ending = b.outcome(claim_draw=False)
        if ending:
            self.send("info string terminal " + ending.termination.name, "bestmove 0000")
            return
        hard, share = parse_go_clock(params, b.turn, move_overhead_ms=self.move_overhead_ms)
        fallback = min(m.uci() for m in b.legal_moves)
        turn = _Turn(start, hard, share, b, fallback, chess960=self.chess960, infinite=("infinite" in params))
        with self.lock:
            self.active = turn
            if self.failure is not None:
                self.finish(turn, "fatal retired engine", "0000")
                return
            if hard == 0:
                self.finish(turn, "expired", "0000")
                return
            if share is not None:
                wait = share - (monotonic_ns() - start) - RESERVE_NS
                if wait <= BUDGET_NS:
                    self.finish(turn, "short_clock")
                    return
                turn.timer = Timer(wait / 1e9, self.finish, args=(turn, "watchdog"))
                turn.timer.daemon = True
                turn.timer.start()
            self.worker.submit(self._search, turn)

    def handle(self, cmd: str, params: list[str]) -> None:
        if cmd in ("position", "go", "stop", "quit", "ucinewgame"):
            self.finish(self.active, cmd)
        if cmd == "uci":
            self.send(
                "id name QUARTZ v1.3.0",
                "id author QUARTZ Team",
                "option name UCI_Chess960 type check default false",
                "option name Move Overhead type spin default 0 min 0 max 5000",
                "uciok",
            )
        elif cmd == "setoption":
            self._setoption(params)
        elif cmd == "position":
            self.board = None
            b = parse_position(params, chess960=self.chess960)
            self.board = b
        elif cmd == "go":
            self._go(params)
        elif cmd == "ponderhit":
            pass
        elif cmd == "ucinewgame":
            self.board = None
            self.resetting = self.worker.submit(self.reset)
        elif cmd == "isready":
            if self.resetting is not None:
                self.resetting.result()
                self.resetting = None
            if self.engine is None or self.failure is not None:
                self.worker.submit(self.ensure).result()
            self.send("readyok")


def serve(lines, output, factory) -> None:
    with ThreadPoolExecutor(max_workers=1) as worker:
        sess = UciSession(output, factory, worker)
        for line in lines:
            words = line.split()
            if not words:
                continue
            cmd, *params = words
            try:
                sess.handle(cmd, params)
            except ValueError as exc:
                if cmd not in ("position", "go", "setoption"):
                    raise
                sess.send(f"info string error {exc}")
                if cmd == "go":
                    sess.send("bestmove 0000")
            if cmd == "quit":
                break
    if sess.failure is not None:
        raise RuntimeError("retired engine") from sess.failure


def _resolve_default_binary() -> Path:
    env_bin = os.getenv("QUARTZ_UCI_BINARY") or os.getenv("QUARTZ_V13_BINARY")
    if env_bin:
        return Path(env_bin)
    b2 = os.getenv("B2")
    if b2:
        for rel in ("v13_rc/release/mcts_demo", "a9/release/mcts_demo"):
            p = Path(b2) / rel
            if p.is_file():
                return p
    return Path("target/release/mcts_demo")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=None, help="Path to mcts_demo binary")
    parser.add_argument("--weights", type=Path, default=None, help="Path to CLIPR-Net .pt checkpoint")
    parser.add_argument("--weights-sha256", default=None, help="Expected SHA-256 of weights")
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="Fall back to native CPU MCTS if CUDA unavailable")
    args = parser.parse_args(argv)

    allow_cpu = args.allow_cpu_fallback or os.getenv("QUARTZ_UCI_FALLBACK", "").lower() == "cpu"
    bin_path = args.binary or _resolve_default_binary()
    if not bin_path.is_file():
        print(f"info string error missing binary: {bin_path}", flush=True)
        return 2

    with redirect_stdout(sys.stderr), ExitStack() as stack:
        def factory():
            cuda_ok = False
            try:
                import torch

                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False

            if cuda_ok:
                try:
                    if args.weights is not None:
                        from tools.v13.dev_replay import digest

                        w_sha = args.weights_sha256 or digest(args.weights)
                        _check(digest(args.weights) == w_sha, "weights SHA-256 mismatch")
                        return GpuNativeBackend(stack, bin_path, args.weights, w_sha)
                    from tools.v13 import a6_field

                    w_path, w_sha = a6_field.latest()[1]["child"]
                    return GpuNativeBackend(stack, bin_path, Path(w_path), w_sha)
                except (ModuleNotFoundError, RuntimeError) as exc:
                    if allow_cpu:
                        print(f"info string gpu_backend_unavailable_falling_back_to_cpu: {exc}", file=sys.__stdout__, flush=True)
                        return CpuFallbackBackend(stack, bin_path)
                    raise
            if allow_cpu:
                return CpuFallbackBackend(stack, bin_path)
            raise RuntimeError("CUDA unavailable and --allow-cpu-fallback not enabled")

        serve(sys.stdin, sys.__stdout__, factory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
