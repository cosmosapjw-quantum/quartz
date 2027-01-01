"""Conservative FIDE 5.2.2 certificate for orthodox and Chess960 pawn endings.

Only import in chess adapters with python-chess installed. This certificate
does not decide general dead positions. Geometric legal_moves remain available
for perft. Clients must check outcome() before playing another move.
"""

import chess


def frozen_wall(board: chess.Board) -> bool:
    """Prove immobility by exploring king paths without the opposing king."""
    if board.occupied != board.pawns | board.kings or not board.is_valid():
        return False
    if board.has_legal_en_passant():
        return False
    pawns = {side: set(board.pieces(chess.PAWN, side)) for side in chess.COLORS}
    for side in chess.COLORS:
        own, enemy = pawns[side], pawns[not side]
        if not own or not enemy:
            return False
        # Every forward square must be blocked by a pawn, never just a king.
        if any(sq + (8 if side else -8) not in own | enemy for sq in own):
            return False
        unsafe = set().union(*(board.attacks(sq) for sq in enemy))
        start = board.king(side)
        if start is None or start in unsafe or unsafe & own:
            return False
        # Every king trajectory before a first capture is included, because
        # the opponent's king and the move order are both ignored.
        reached = {start}
        stack = [start]
        while stack:
            sq = stack.pop()
            for dest in chess.scan_forward(chess.BB_KING_ATTACKS[sq]):
                if dest in unsafe or dest in own or dest in reached:
                    continue
                if dest in enemy:
                    return False
                reached.add(dest)
                stack.append(dest)
    return True


class Board(chess.Board):
    """VARIANT_DRAW denotes the additional frozen-wall certificate only.

    python-chess has no general DEAD_POSITION enumeration. Standard material,
    mate, stalemate, repetition and clock outcomes retain their own labels.
    """

    def outcome(self, *, claim_draw: bool = False) -> chess.Outcome | None:
        if frozen_wall(self):
            return chess.Outcome(chess.Termination.VARIANT_DRAW, None)
        return super().outcome(claim_draw=claim_draw)
