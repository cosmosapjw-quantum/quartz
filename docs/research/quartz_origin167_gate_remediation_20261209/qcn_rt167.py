"""Action geometry and full-channel spatial inputs for Origin167 models."""

import numpy as np


RAYS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
KNIGHTS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))


def decode_chess_action(action, player):
    """Return (from, to, type, underpromotion), where 0 means no underpromotion."""
    if not 0 <= action < 4672 or player not in (-1, 1):
        raise ValueError("invalid chess action or player")
    src, plane = divmod(action, 73)
    rank, file = divmod(src, 8)
    under = 0
    if plane < 56:
        direction, steps = divmod(plane, 7)
        df, dr = RAYS[direction]
        df *= steps + 1
        dr *= steps + 1
        kind = 2
    elif plane < 64:
        df, dr = KNIGHTS[plane - 56]
        kind = 3
    else:
        direction, piece = divmod(plane - 64, 3)
        df, dr = direction - 1, player
        kind, under = 4 + piece, 1 + piece
    file += df
    rank += dr
    if not (0 <= rank < 8 and 0 <= file < 8):
        raise ValueError("action exits chess board")
    return src, rank * 8 + file, kind, under


def spatial_tokens(planes, channels, rows, cols):
    """Append normalized geometry after *all* spatial channels."""
    planes = np.asarray(planes, dtype=np.float32).reshape(channels, rows * cols)
    r, c = np.indices((rows, cols), dtype=np.float32).reshape(2, -1)
    rn = 2 * r / max(1, rows - 1) - 1
    cn = 2 * c / max(1, cols - 1) - 1
    edge = (r == 0) | (r == rows - 1) | (c == 0) | (c == cols - 1)
    return np.column_stack((planes.T, rn, cn, np.hypot(rn, cn), edge))
