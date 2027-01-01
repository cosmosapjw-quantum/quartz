"""Deterministic state-machine and host-clock tests. Never start CUDA."""

from contextlib import closing
from io import StringIO
import os
from threading import Event
import pytest
from tools.v13 import a7_uci as u

chess = pytest.importorskip("chess")


class Engine:
    identity = "mock"

    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.reset_count = 0
        self.calls = []

    def reset(self):
        assert self.release.is_set()
        self.reset_count += 1

    def search(self, b, clock):
        self.calls.append((b.ply(), clock))
        self.started.set()
        assert self.release.wait(3)
        return max(m.uci() for m in b.legal_moves), "mock"


def test_stop_during_search_and_reset():
    e = Engine()
    out = StringIO()

    def feed():
        yield "uci"
        yield "isready"
        yield "position startpos"
        yield "go wtime 30000 btime 30000"
        assert e.started.wait(3)
        yield "isready"
        assert out.getvalue().count("readyok") == 2
        yield "stop"
        yield "stop"
        assert out.getvalue().count("bestmove") == 1
        yield "ucinewgame"
        e.release.set()
        yield "isready"
        assert e.reset_count == 1
        yield "go"
        yield "position startpos moves e2e4"
        yield "go"

    u.serve(feed(), out, lambda: e)
    assert [s for s in out.getvalue().splitlines() if s.startswith("bestmove")] == [
        "bestmove a2a3",
        "bestmove 0000",
        "bestmove h7h6",
    ]
    assert e.calls == [(0, "wall"), (1, "virtual")]


def test_stale_frames_are_discarded():
    e = Engine()
    out = StringIO()

    def feed():
        yield "position startpos"
        yield "go"
        assert e.started.wait(3)
        yield "position startpos moves e2e4"
        yield "go"
        yield "go"
        yield "ucinewgame"
        assert out.getvalue().count("bestmove") == 3
        e.release.set()
        yield "isready"

    u.serve(feed(), out, lambda: e)
    assert out.getvalue().count("bestmove") == 3
    assert len(e.calls) == 1 and e.reset_count == 1


@pytest.mark.parametrize(
    "args",
    [
        "wtime 10",
        "btime 1",
        "wtime 20 btime -3",
        "wtime 3 btime 2 wtime 300",
        "movetime 1 wtime 10 btime 20",
        "wtime 100 btime 33 movestogo 0",
        "wtime 10 btime 8 btime",
        "movetime 1e3",
        "infinite",
        "movetime 4294967296",
        "movetime ０",
    ],
)
def test_malformed_limits(args):
    with pytest.raises(ValueError):
        u.clock(args.split(), True)


def test_clock_math():
    args = "wtime 100 btime 20 winc 10 binc 1 movestogo 10".split()
    assert u.clock(args, True) == (100000000, 19000000)
    assert u.clock(args, False) == (20000000, 2900000)
    assert u.clock("wtime 1 btime 9 winc 8000 movestogo 3".split(), True) == (
        1000000,
        1000000,
    )
    assert u.clock("movetime 8".split(), False) == (8000000, 8000000)
    assert u.clock([], False) == (None, None)


def test_clock_flag_and_terminal():
    e = Engine()
    out = StringIO()
    u.serve(
        [
            "position startpos moves e2e4",
            "go wtime 10000 btime 0 binc 500",
            "go movetime 1",
            "position startpos moves f2f3 e7e5 g2g4 d8h4",
            "go movetime 0",
            "position startpos moves e2e5",
            "go",
        ],
        out,
        lambda: e,
    )
    text = out.getvalue()
    assert not e.calls
    assert "flag_fall" in text and "emergency" in text
    assert "CHECKMATE" in text and text.count("bestmove 0000") == 3
    assert "bestmove a7a5" in text


def test_legal_claim_is_not_automatic():
    cycle = "g1f3 g8f6 f3g1 f6g8 ".split()
    b = u.position(["startpos", "moves"] + cycle * 2)
    assert b.can_claim_threefold_repetition() and not b.is_game_over()
    b = u.position(["startpos", "moves"] + cycle * 4)
    assert b.is_fivefold_repetition()
    with pytest.raises(ValueError):
        u.position(["startpos", "moves"] + cycle * 4 + ["a2a3"])


@pytest.mark.parametrize("move", ["b7a8n", "b7a8b", "b7a8r", "b7a8q"])
def test_promotion(move):
    b = u.position(
        ("startpos moves a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2 " + move).split()
    )
    assert b.piece_at(chess.A8).symbol().lower() == move[-1]


@pytest.mark.parametrize(
    "words",
    [
        "",
        "fen 8/8",
        "startpos moves",
        "startpos moves 0000",
        "startpos moves e2e4 e7e5 g1f3 b8c6 f1e2 g8f6 e1h1",
    ],
)
def test_bad_position(words):
    with pytest.raises(ValueError):
        u.position(words.split())


def long_history():
    import chess
    import random

    b = chess.Board()
    rng = random.Random("quartz-a7-1024")
    for i in range(1025):
        legal = list(b.legal_moves)
        moves = [
            m
            for m in legal
            if not b.is_capture(m)
            and b.piece_type_at(m.from_square)
            == (chess.PAWN if b.halfmove_clock >= 128 else chess.KNIGHT)
            and not b.gives_check(m)
        ]
        rng.shuffle(moves)
        for m in moves:
            b.push(m)
            if not b.is_game_over():
                break
            b.pop()
        else:
            raise AssertionError(i)
    return [m.uci() for m in b.move_stack]


def test_long_game_not_an_automatic_draw():
    moves = long_history()
    for n in (1023, 1024, 1025):
        b = u.position(["startpos", "moves"] + moves[:n])
        assert b.ply() == n and not b.is_game_over()
    with pytest.raises(ValueError):
        u.position(["startpos", "moves"] + ["e2e4"] * (u.MAX_PLIES + 1))


@pytest.mark.skipif(
    os.environ.get("A7_UCI_CPU_RUST") != "1", reason="local audited Rust binary"
)
def test_native_long_history():
    from tools.v13 import a6_cycle, a6_play, dev_learning
    from tools.v13.a6_rules import index

    moves = long_history()
    binary = a6_cycle.wire()
    with (
        closing(dev_learning.PlanesEncoder(binary)) as enc,
        a6_play.c.LegalProbe(binary) as probe,
    ):
        for n in (1023, 1024, 1025):
            b = u.position(["startpos", "moves"] + moves[:n])
            table = u.ChessProbe(probe).read("chess", moves[:n])
            state = enc.read("chess", [index(m) for m in b.move_stack])
            a6_play.c.legal(b, table, state["legal"])
            assert a6_play.c.outcome(b, state) is None
            assert table == {index(m): m.uci() for m in b.legal_moves}


def test_forfeit_requires_material_or_legal_line():
    from tools.v13.a7_clock import adjudicate

    b = chess.Board()
    assert adjudicate(b, 1, 0) == "IN_TIME"
    assert adjudicate(b, 1, 1) == "FLAG_NEEDS_ARBITER"
    assert adjudicate(b, 1, 1, "f2f3 e7e5 g2g4 d8h4".split()) == "FLAG_LOSS"
    with pytest.raises(ValueError):
        adjudicate(b, 1, 1, ["e2e4"])
    b = chess.Board("4k3/8/8/8/8/8/R7/4K3 w - - 0 1")
    assert adjudicate(b, 1, 1) == "FLAG_DRAW"
    assert (
        adjudicate(u.position("startpos moves f2f3 e7e5 g2g4 d8h4".split()), 1, 1)
        == "CHECKMATE"
    )


def test_subprocess_transcript():
    from tools.v13.a7_clock import run

    report = run()
    assert report["backend"] == "mock"
    assert len(report["rows"]) == 8
    assert not any(r["backend_reply"] or r["searched"] for r in report["rows"])
    assert report["rows"][-1]["clock_result"] == "FLAG_LOSS"
    assert report["rows"][-2]["emergency"]


def test_fallback_watchdog_intercepts_stalled_worker():
    e = Engine()
    done = Event()

    class Output(StringIO):
        def flush(self):
            if "bestmove" in self.getvalue():
                done.set()

    out = Output()

    def feed():
        yield "isready"
        yield "position startpos"
        yield "go movetime 150"
        assert e.started.wait(2)
        assert done.wait(2)
        e.release.set()
        yield "stop"

    u.serve(feed(), out, lambda: e)
    assert out.getvalue().count("bestmove") == 1
    assert "emergency" in out.getvalue() and "watchdog" in out.getvalue()


def test_bad_search_retires_engine():
    e = Engine()
    e.search = lambda *_: ("a1h8", "invalid")
    out = StringIO()
    with pytest.raises(RuntimeError, match="retired"):
        u.serve(["position startpos", "go"], out, lambda: e)
    assert "fatal" in out.getvalue() and out.getvalue().count("bestmove 0000") == 1
