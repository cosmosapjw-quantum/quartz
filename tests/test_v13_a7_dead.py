import pytest

chess = pytest.importorskip("chess")
from quartz.dead import Board, frozen_wall  # noqa: E402


def test_wall_adjudicated_on_closing_move():
    b = Board("k7/8/8/p1p1p1p1/2P1P1P1/P7/8/K7 w - - 0 1")
    assert not frozen_wall(b) and b.outcome() is None
    b.push_uci("a3a4")
    assert frozen_wall(b) and frozen_wall(chess.Board(b.fen()))
    assert b.outcome().termination == chess.Termination.VARIANT_DRAW
    assert b.is_game_over() and b.result() == "1/2-1/2"
    assert b.copy().outcome() == b.outcome(claim_draw=True)
    b.pop()
    assert not b.is_game_over()


@pytest.mark.parametrize(
    "fen",
    [
        "k7/8/8/p1p1p3/P1P1P3/8/8/K7 w - - 0 1",
        "k7/8/8/p1ppp1p1/P1PPP1P1/8/8/K7 w - - 0 1",
        "k7/8/8/p1p1p1p1/P1P1P1P1/8/8/K1N5 w - - 0 1",
        "k7/8/2K5/p1p1p1p1/P1P1P1P1/8/8/8 w - - 0 1",
        "k7/8/8/p1p1p1p1/PKP1P1P1/8/8/8 w - - 0 1",
        "7k/6Q1/5K2/8/8/8/8/8 b - - 150 75",
        "4k3/8/8/8/8/8/8/R3K3 w - - 99 50",
    ],
)
def test_near_misses_and_orthodox_outcomes(fen):
    b = Board(fen)
    assert not frozen_wall(b)
    for claim in (True, False):
        assert b.outcome(claim_draw=claim) == chess.Board(fen).outcome(claim_draw=claim)


def test_all_locked_rank_pairs_match_exhaustive_rust_audit():
    # Rust independently checked all accepted positions by joint graph traversal.
    accepted = {73, 74, 82, 85, 146, 149, 165, 169, 170}
    for rank in range(1, 6):
        for mask in range(1, 256):
            b = Board(None)
            b.set_piece_at(chess.A1, chess.Piece.from_symbol("K"))
            b.set_piece_at(chess.H8, chess.Piece.from_symbol("k"))
            for f in range(8):
                if mask & (1 << f):
                    b.set_piece_at(rank * 8 + f, chess.Piece.from_symbol("P"))
                    b.set_piece_at((rank + 1) * 8 + f, chess.Piece.from_symbol("p"))
            for side in (False, True):
                b.turn = side
                assert frozen_wall(b) == (mask in accepted), b.fen()
