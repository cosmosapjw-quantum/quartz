"""Exercise the serial UCI state machine without starting a GPU or an opponent."""

from contextlib import closing
from io import StringIO
import os

import pytest

from tools.v13 import a6_uci as u


class Mock:
    identity = "test"

    def __init__(self):
        self.clocks = []
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def search(self, board, clock):
        self.clocks.append(clock)
        return min(m.uci() for m in board.legal_moves), f"clock {clock}"


def run(commands, engine):
    stream = StringIO()
    u.serve(commands.splitlines(), stream, lambda: engine)
    return stream.getvalue().splitlines()


@pytest.fixture
def chess():
    return pytest.importorskip("chess")


def test_interrupt_and_empty():
    output = run("\nuci\nisready\nstop\ngo\nquit\nuci", Mock())
    assert output.count("uciok") == 1
    assert "readyok" in output and output[-1] == "bestmove 0000"


def test_game_reset_and_limits(chess):
    engine = Mock()
    result = run(
        "uci\nisready\nposition startpos\ngo\nposition startpos moves e2e4\ngo movetime 8\nucinewgame\ngo\nquit",
        engine,
    )
    assert engine.clocks == ["virtual", "wall"] and engine.reset_count == 1
    assert [s for s in result if s.startswith("bestmove")] == [
        "bestmove a2a3",
        "bestmove a7a5",
        "bestmove 0000",
    ]


@pytest.mark.parametrize(
    "limit",
    [
        "depth 8",
        "wtime 100 btime 100",
        "nodes 4",
        "infinite",
        "ponder",
        "movetime 7",
        "movetime 8 depth 4",
    ],
)
def test_unsupported_never_searches(chess, limit):
    engine = Mock()
    output = run(f"position startpos\ngo {limit}\nquit", engine)
    assert not engine.clocks and output[-1] == "bestmove 0000"
    assert any("error" in s for s in output)


CASTLE = "e2e4 e7e5 g1f3 b8c6 f1e2 g8f6"
MATE = "f2f3 e7e5 g2g4 d8h4"


@pytest.mark.parametrize(
    "argument",
    [
        "",
        "fen xxx",
        "startpos moves",
        "startpos junk",
        "startpos moves e2e5",
        "startpos moves E2E4",
        "startpos moves 0000",
        "startpos moves e2e4 e2e3",
        "startpos moves e2e4q",
        "startpos moves " + CASTLE + " e1h1",
        "startpos moves " + MATE + " a2a3",
        "startpos moves" + " a2a3" * 1025,
    ],
)
def test_bad_position_invalidates_previous(chess, argument):
    engine = Mock()
    lines = run(f"position startpos\nposition {argument}\ngo", engine)
    assert not engine.clocks and lines[-1] == "bestmove 0000"
    assert lines[0].startswith("info string error")


def test_automatic_game_end(chess):
    engine = Mock()
    cycle = " g1f3 g8f6 f3g1 f6g8"
    result = run(
        f"position startpos moves{cycle * 2}\ngo\nposition startpos moves{cycle * 4}\ngo\nposition startpos moves {MATE}\ngo",
        engine,
    )
    assert engine.clocks == ["virtual"]
    assert "info string terminal FIVEFOLD_REPETITION" in result
    assert "info string terminal CHECKMATE" in result
    assert result.count("bestmove 0000") == 2


def test_bad_native_result_fails_closed(chess):
    engine = Mock()
    engine.search = lambda *_: ("a1a8", "invalid")
    output = StringIO()
    with pytest.raises(ValueError, match="illegal reply"):
        u.serve(["position startpos", "go", "go"], output, lambda: engine)
    assert output.getvalue().count("bestmove 0000") == 1


def test_identity_pair():
    assert u.credentials(None, None) is None
    assert u.credentials("model.pt", "0" * 64)[0].name == "model.pt"
    for bad in ((None, "0" * 64), ("model.pt", None), ("x", "a" * 63), ("x", "g" * 64)):
        with pytest.raises(ValueError):
            u.credentials(*bad)


def valid():
    return dict(
        clock="virtual",
        budget_scope="search",
        budget_us=8000,
        controller_mode="ctl",
        evaluator_loaded=True,
        evaluator_sha256="sha",
        observer_sha256="obs",
        blocks=4,
        sims_total=2,
        chosen_idx=1,
        move_str="e2e4",
        visit_probs=[[1, 1]],
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(evaluator_loaded=False),
        dict(observer_sha256="wrong"),
        dict(evaluator_sha256="wrong"),
        dict(controller_mode="learned"),
        dict(clock="wall"),
        dict(budget_scope="request"),
        dict(blocks=5),
        dict(sims_total=0),
        dict(chosen_idx=True),
        dict(move_str="e2e3"),
        dict(visit_probs=[[1, 0.3], [1, 0.7]]),
        dict(visit_probs=[[4, 1]]),
        dict(visit_probs=[[1, float("nan")]]),
        dict(error="no worker"),
    ],
)
def test_worker_response(chess, change):
    table = {1: "e2e4", 2: "e2e3"}
    args = ("virtual", "sha", "obs", "ctl", table)
    assert u.check_result(chess.Board(), valid(), *args) == "e2e4"
    with pytest.raises(ValueError):
        u.check_result(chess.Board(), dict(valid(), **change), *args)


def test_zero_sims_mate(chess):
    board = u.position("startpos moves f2f3 e7e5 g2g4".split())
    r = dict(valid(), sims_total=0, blocks=0, move_str="d8h4")
    assert (
        u.check_result(board, r, "virtual", "sha", "obs", "ctl", {1: "d8h4", 2: "d8e7"})
        == "d8h4"
    )


@pytest.mark.skipif(
    os.environ.get("A6_UCI_CPU_RUST") != "1", reason="local audited Rust binary"
)
def test_local_rules_and_request_only(chess, monkeypatch):
    # Never construct Native's GPU service. Run both real Rust rules paths.
    from tools.v13 import a6_play as play, dev_learning as learn

    worker = object.__new__(u.Native)
    worker.observer = "obs"
    worker.model = "sha"
    worker.service = None
    with (
        closing(learn.PlanesEncoder(play.binary())) as enc,
        play.c.LegalProbe(play.binary()) as probe,
    ):
        worker.enc = enc
        worker.rules = probe

        def fake_send(service, req):
            assert req["require_evaluator"] and req["virtual_clock_blocks"] == 4
            table = probe.read("chess", req["moves"])
            idx = min(table)
            r = dict(
                valid(),
                controller_mode=play.d.A,
                chosen_idx=idx,
                move_str=table[idx],
                visit_probs=[[idx, 1]],
            )
            return dict(response=r, e2e_ns=0)

        monkeypatch.setattr(play.c.arena.c.c.play, "send", fake_send)
        for tokens in (
            "startpos",
            "startpos moves " + CASTLE + " e1g1",
            "startpos moves e2e4 a7a6 e4e5 d7d5 e5d6",
            "startpos moves a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2 b7a8n",
        ):
            board = u.position(tokens.split())
            move, _ = worker.search(board, "virtual")
            assert move in {m.uci() for m in board.legal_moves}
