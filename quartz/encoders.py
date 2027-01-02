"""
Game-Agnostic Board Encoders for QUARTZ AlphaZero
==================================================

Each encoder transforms a game-specific state into a (C, H, W) tensor
suitable for the AlphaZero neural network. The encoder also provides
the inverse (tensor → flat board) for TreeMCTS board reconstruction.

Encoder contract:
  - encode(board_flat, player) → np.ndarray (C, H, W)
  - decode(enc, player) → np.ndarray (board_size², dtype=int8)
  - heuristic_prior(board_flat, player) → np.ndarray (n_actions,)
  - fast_leaf_value(board_flat, last_move, mover) → float
  - n_channels: int
  - board_size: int
  - n_actions: int
"""

import numpy as np
from abc import ABC, abstractmethod


class GameEncoder(ABC):
    """Base class for all game encoders."""

    @property
    @abstractmethod
    def n_channels(self) -> int: ...

    @property
    @abstractmethod
    def board_size(self) -> int: ...

    @property
    @abstractmethod
    def n_actions(self) -> int: ...

    @property
    def win_length(self) -> int:
        """Win condition length (0 for non-connect games like Go/Chess)."""
        return 0

    @abstractmethod
    def encode(self, board_flat: np.ndarray, player: int) -> np.ndarray:
        """Encode board to (C, H, W) tensor."""
        ...

    @abstractmethod
    def decode(self, enc: np.ndarray, player: int) -> np.ndarray:
        """Reconstruct flat board from encoded tensor."""
        ...

    def heuristic_prior(self, board_flat: np.ndarray, player: int) -> np.ndarray:
        """Domain-specific heuristic prior. Default: uniform over legal."""
        legal = (board_flat == 0).astype(np.float32)
        s = legal.sum()
        return (
            legal / s
            if s > 0
            else np.ones(self.n_actions, dtype=np.float32) / self.n_actions
        )

    def fast_leaf_value(
        self, board_flat: np.ndarray, last_move: int, mover: int
    ) -> float:
        """O(1) leaf evaluation from last move. Default: 0."""
        return 0.0

    def legal_mask(self, board_flat: np.ndarray) -> np.ndarray:
        """Binary mask of legal actions."""
        bs2 = self.board_size**2
        mask = np.zeros(self.n_actions, dtype=np.float32)
        for i in range(min(bs2, self.n_actions)):
            if board_flat[i] == 0:
                mask[i] = 1.0
        return mask


# ════════════════════════════════════════════
# § Gomoku Encoder (gomoku7, gomoku15, etc.)
# ════════════════════════════════════════════


class GomokuEncoder(GameEncoder):
    """3-plane encoder for Gomoku variants.

    Planes:
      0: current player's stones
      1: opponent's stones
      2: color indicator (1.0 if current player is black)
    """

    def __init__(self, board_size: int = 15, win_len: int = 5, variant: str | None = None):
        self._board_size = board_size
        self._win_len = win_len
        if variant is None:
            if board_size == 3 and win_len == 3:
                variant = "tictactoe"
            elif board_size == 7 and win_len == 4:
                variant = "gomoku7"
            else:
                variant = "gomoku15_free"
        self._variant = str(variant)

    def _requires_exact_win(self, side: int) -> bool:
        if self._variant in ("gomoku15_std", "gomoku15_caro"):
            return True
        if self._variant in ("gomoku15_omok", "gomoku15_renju") and side == 1:
            return True
        return False

    def legal_mask(self, board_flat: np.ndarray, player: int = 1) -> np.ndarray:
        """Binary mask of legal actions, excluding Black forbidden moves in Omok/Renju."""
        bs2 = self._board_size ** 2
        limit = min(bs2, self.n_actions)
        mask = np.zeros(self.n_actions, dtype=np.float32)
        flat = np.asarray(board_flat).ravel()
        for i in range(limit):
            if flat[i] == 0:
                mask[i] = 1.0
        if player == 1 and self._variant in ("gomoku15_omok", "gomoku15_renju"):
            from quartz.game_adapters import GomokuGameAdapter

            adapter = GomokuGameAdapter(
                board_size=self._board_size,
                win_len=self._win_len,
                variant=self._variant,
            )
            board_list = [int(flat[i]) for i in range(bs2)]
            adapter._board = board_list
            adapter._player = 1
            for i in range(limit):
                if mask[i] > 0.5 and adapter.is_forbidden(i):
                    mask[i] = 0.0
        return mask

    @property
    def n_channels(self) -> int:
        return 17

    @property
    def board_size(self) -> int:
        return self._board_size

    @property
    def n_actions(self) -> int:
        return self._board_size**2

    @property
    def win_length(self) -> int:
        return self._win_len

    def encode(self, board_flat, player):
        """17-channel encoding (t=0 only, no history). Planes 0-1: my/opp stones, plane 16: color."""
        bs = self._board_size
        enc = np.zeros((17, bs, bs), dtype=np.float32)
        arr = np.asarray(board_flat).reshape(bs, bs)
        enc[0] = arr == player
        enc[1] = (arr != 0) & (arr != player)
        if player == 1:
            enc[16] = 1.0
        return enc

    def decode(self, enc, player):
        bs = self._board_size
        board = np.zeros(bs * bs, dtype=np.int8)
        view = board.reshape(bs, bs)
        view[enc[0] > 0.5] = player
        view[enc[1] > 0.5] = -player
        return board

    def heuristic_prior(self, board_flat, player):
        """Pattern-based prior: adjacency + threat detection.

        Called once at root. O(n² × 4 directions).
        """
        bs = self._board_size
        n2 = bs * bs
        wl = self._win_len

        # Vectorized adjacency bonus: each empty cell scores 0.5 per
        # non-zero neighbor in the 8-neighborhood. Equivalent to
        # convolving a 3x3 ones-minus-center kernel with the |arr|>0 mask.
        arr = np.asarray(board_flat).reshape(bs, bs).astype(np.int8, copy=False)
        nonzero = (arr != 0).astype(np.int32)
        padded = np.pad(nonzero, 1, mode="constant")
        neighbor_sum = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + +padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        )
        scores = neighbor_sum.reshape(n2).astype(np.float32) * 0.5

        # Vectorized center bias.
        rs, cs = np.indices((bs, bs))
        center = bs // 2
        bias = (
            np.maximum(0, bs - np.abs(rs - center) - np.abs(cs - center)).astype(
                np.float32
            )
            * 0.2
        )
        scores += bias.reshape(n2)

        # Mask out occupied (and forbidden for Black in Omok/Renju) cells.
        lmask = self.legal_mask(arr.reshape(n2), player=player)
        legal_bool = lmask > 0.5
        scores = np.where(legal_bool, scores, 0.0).astype(np.float32)

        # Vectorized threat-pattern scan. For each (direction, side),
        # compute per-cell run-length and open-end counts as 2D arrays
        # by walking k=1..bs-1 in each half-ray and AND-ing alive masks.
        # Replaces the prior O(n² × 4 dirs × 2 sides × 2 signs × bs)
        # Python ray-walk with O(bs) numpy ops on bs×bs masks.
        opp = -player
        threat_2d = np.zeros((bs, bs), dtype=np.float32)

        def _shift_eq(mask, dy, dx):
            # mask[r+dy, c+dx], OOB → False.
            out = np.zeros_like(mask)
            r0, c0 = max(0, -dy), max(0, -dx)
            r1, c1 = bs - max(0, dy), bs - max(0, dx)
            if r0 < r1 and c0 < c1:
                out[r0:r1, c0:c1] = mask[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
            return out

        is_empty = arr == 0
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for side in (player, opp):
                mult = 1.0 if side == player else 0.8
                exact_req = self._requires_exact_win(side)
                is_side = arr == side

                cnt = np.zeros((bs, bs), dtype=np.int32)
                oe = np.zeros((bs, bs), dtype=np.int32)
                for sign in (1, -1):
                    sdy, sdx = sign * dr, sign * dc
                    alive = np.ones((bs, bs), dtype=bool)  # alive at k=0
                    for k in range(1, bs):
                        side_k = _shift_eq(is_side, k * sdy, k * sdx)
                        empty_k = _shift_eq(is_empty, k * sdy, k * sdx)
                        alive_k = alive & side_k
                        # Cells that stop at offset k: were alive at k-1, not at k.
                        stopped = alive & ~alive_k
                        oe += (stopped & empty_k).astype(np.int32)
                        cnt += alive_k.astype(np.int32)
                        alive = alive_k
                        if not alive.any():
                            break

                # Replicate threshold ladder per cell while excluding overlines
                # (cnt >= wl => placing creates >= wl+1) when exact win length is required.
                t = np.zeros((bs, bs), dtype=np.float32)
                if exact_req:
                    overline = cnt >= wl
                    big = cnt == (wl - 1)
                    semi = (cnt == (wl - 2)) & (oe >= 1) & ~big
                    small = (cnt >= 1) & ~overline & ~big & ~semi
                else:
                    big = cnt >= (wl - 1)
                    semi = (cnt == (wl - 2)) & (oe >= 1) & ~big
                    small = (cnt >= 1) & ~big & ~semi
                t = np.where(big, 100.0 * mult, t)
                t = np.where(semi, 15.0 * mult, t)
                t = np.where(small, cnt.astype(np.float32) * mult, t)
                threat_2d += t

        scores += np.where(legal_bool, threat_2d.reshape(n2), 0.0)

        s = scores.sum()
        if s > 0:
            scores /= s
        elif lmask.sum() > 0:
            scores = lmask / lmask.sum()
        return scores

    def fast_leaf_value(self, board_flat, last_move, mover):
        """O(4 directions) leaf evaluation from last move (variant-aware)."""
        if last_move < 0:
            return 0.0
        bs = self._board_size
        wl = self._win_len
        exact_req = self._requires_exact_win(mover)
        r0, c0 = last_move // bs, last_move % bs
        threat = 0
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cnt = 1
            open_ends = 0
            fwd_blocked = False
            bwd_blocked = False
            for sign in (1, -1):
                nr, nc = r0 + sign * dr, c0 + sign * dc
                while (
                    0 <= nr < bs and 0 <= nc < bs and board_flat[nr * bs + nc] == mover
                ):
                    cnt += 1
                    nr += sign * dr
                    nc += sign * dc
                if 0 <= nr < bs and 0 <= nc < bs and board_flat[nr * bs + nc] == 0:
                    open_ends += 1
                else:
                    if sign == 1:
                        fwd_blocked = True
                    else:
                        bwd_blocked = True
            if self._variant == "gomoku15_caro":
                won = cnt == wl and not (fwd_blocked and bwd_blocked)
            elif exact_req:
                won = cnt == wl
            else:
                won = cnt >= wl
            if won:
                return 1.0
            if exact_req and cnt >= wl:
                continue
            if cnt == wl - 1 and open_ends >= 1:
                threat += 50
            elif cnt == wl - 2 and open_ends >= 2:
                threat += 10
            elif cnt >= 2:
                threat += cnt
        return float(np.tanh(threat / 50.0))


# ════════════════════════════════════════════
# § Go Encoder (9×9, 19×19)
# ════════════════════════════════════════════


class GoEncoder(GameEncoder):
    """17-plane AlphaGo-Zero-style history encoder for Go (matching Rust Go::encode_planes).

    Planes 0-15:  8 timesteps (t=0..7) of (current player's stones, opponent's stones)
                  (`encode()` populates t=0 planes 0-1; full history is built by
                  `encode_board_with_history` / Rust `Go::encode_planes_into`).
    Plane 16:     color indicator (1.0 if current player is black, else 0.0)
    """

    def __init__(self, board_size: int = 9):
        self._board_size = board_size

    @property
    def n_channels(self) -> int:
        return 17

    @property
    def board_size(self) -> int:
        return self._board_size

    @property
    def n_actions(self) -> int:
        return self._board_size**2 + 1  # +1 for pass

    def _count_liberties(self, board_flat, pos, color):
        """Count liberties of the group containing `pos`."""
        bs = self._board_size
        visited = set()
        liberties = set()
        stack = [pos]
        while stack:
            p = stack.pop()
            if p in visited:
                continue
            visited.add(p)
            r, c = p // bs, p % bs
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < bs and 0 <= nc < bs:
                    np_ = nr * bs + nc
                    if board_flat[np_] == 0:
                        liberties.add(np_)
                    elif board_flat[np_] == color and np_ not in visited:
                        stack.append(np_)
        return len(liberties)

    def encode(self, board_flat, player):
        """17-channel encoding (t=0 only, no history). Planes 0-1: my/opp stones, plane 16: color."""
        bs = self._board_size
        enc = np.zeros((17, bs, bs), dtype=np.float32)
        arr = np.asarray(board_flat).reshape(bs, bs)
        enc[0] = arr == player
        enc[1] = (arr != 0) & (arr != player)
        if player == 1:
            enc[16] = 1.0
        return enc

    def decode(self, enc, player):
        bs = self._board_size
        board = np.zeros(bs * bs, dtype=np.int8)
        view = board.reshape(bs, bs)
        view[enc[0] > 0.5] = player
        view[enc[1] > 0.5] = -player
        return board

    def legal_mask(self, board_flat: np.ndarray) -> np.ndarray:
        """Binary mask of empty board intersections plus pass action (N*N)."""
        mask = super().legal_mask(board_flat)
        mask[self._board_size ** 2] = 1.0
        return mask


# ════════════════════════════════════════════
# § Chess Encoder (8×8)
# ════════════════════════════════════════════


class ChessEncoder(GameEncoder):
    """36-plane encoder for Chess with 4672 AlphaZero-style actions."""

    @property
    def n_channels(self) -> int:
        return 36

    @property
    def board_size(self) -> int:
        return 8

    @property
    def n_actions(self) -> int:
        return 4672

    def encode(self, board_flat, player):
        """36-channel chess encoding (t=0, no history).
        0-5: my pieces, 6-11: opp pieces, 12-13: repetition,
        14-27: history (zero), 28: color, 29: move count,
        30-33: castling, 34: halfmove, 35: EP."""
        enc = np.zeros((36, 8, 8), dtype=np.float32)
        is_white = player == 1
        if len(board_flat) == 64:
            for i in range(64):
                r, c = i // 8, i % 8
                v = int(board_flat[i])
                if v == 0:
                    continue
                # Map to my/opp relative encoding
                if v > 0:  # white piece
                    plane = (v - 1) if is_white else (v - 1 + 6)
                else:  # black piece
                    plane = (abs(v) - 1 + 6) if is_white else (abs(v) - 1)
                if 0 <= plane < 12:
                    enc[plane, r, c] = 1.0
        if is_white:
            enc[28] = 1.0
        # Plane 13 mirrors Rust encoder revision v2: current occurrence always present (rep_count >= 1).
        enc[13] = 1.0
        return enc

    def encode_fen(self, fen, *, history_hashes=None, board_history=None):
        """Encode full 36-plane AlphaZero v2 tensor directly from FEN + optional history."""
        from quartz.selfplay_runtime import encode_chess_fen

        return encode_chess_fen(
            fen,
            history_hashes=history_hashes,
            board_history=board_history,
        )

    def decode(self, enc, player):
        board = np.zeros(64, dtype=np.int8)
        is_white = player == 1
        for r in range(8):
            for c in range(8):
                for p in range(6):
                    if enc[p, r, c] > 0.5:
                        # "my" piece
                        board[r * 8 + c] = (p + 1) if is_white else -(p + 1)
                        break
                    elif enc[6 + p, r, c] > 0.5:
                        # "opp" piece
                        board[r * 8 + c] = -(p + 1) if is_white else (p + 1)
                        break
        return board


class OthelloEncoder(GameEncoder):
    """4-plane encoder matching Rust `Othello<N>`: [me, opp, legal_mask, parity]."""

    def __init__(self, board_size: int = 8):
        self._board_size = board_size

    @property
    def n_channels(self) -> int:
        return 4

    @property
    def board_size(self) -> int:
        return self._board_size

    @property
    def n_actions(self) -> int:
        return self._board_size**2 + 1

    def encode(self, board_flat, player):
        bs = self._board_size
        enc = np.zeros((4, bs, bs), dtype=np.float32)
        arr = np.asarray(board_flat).reshape(bs, bs)
        enc[0] = arr == player
        enc[1] = arr == -player
        mask = self.legal_mask(board_flat, player=player)
        enc[2] = mask[: bs * bs].reshape(bs, bs)
        enc[3] = 1.0 if player == 1 else -1.0
        return enc

    def decode(self, enc, player):
        bs = self._board_size
        board = np.zeros(bs * bs, dtype=np.int8)
        view = board.reshape(bs, bs)
        view[enc[0] > 0.5] = player
        view[enc[1] > 0.5] = -player
        return board

    def legal_mask(self, board_flat: np.ndarray, player: int = 1) -> np.ndarray:
        bs = self._board_size
        arr = np.asarray(board_flat).reshape(bs, bs)
        opp = -player
        mask = np.zeros(self.n_actions, dtype=np.float32)
        for r in range(bs):
            for c in range(bs):
                if arr[r, c] != 0:
                    continue
                ok = False
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        seen_opp = False
                        while 0 <= nr < bs and 0 <= nc < bs and arr[nr, nc] == opp:
                            seen_opp = True
                            nr += dr
                            nc += dc
                        if seen_opp and 0 <= nr < bs and 0 <= nc < bs and arr[nr, nc] == player:
                            ok = True
                            break
                    if ok:
                        break
                if ok:
                    mask[r * bs + c] = 1.0
        if mask[: bs * bs].sum() == 0.0:
            mask[bs * bs] = 1.0
        return mask


class Connect4Encoder(GameEncoder):
    """2-plane encoder matching Rust `Gravity::encode_planes_into` (6x7, 7 column actions)."""

    @property
    def n_channels(self) -> int:
        return 2

    @property
    def board_size(self) -> int:
        return 7

    @property
    def n_actions(self) -> int:
        return 7

    def encode(self, board_flat, player):
        arr = np.asarray(board_flat).reshape(6, 7)
        enc = np.zeros((2, 6, 7), dtype=np.float32)
        enc[0] = arr == player
        enc[1] = arr == -player
        return enc

    def decode(self, enc, player):
        board = np.zeros(42, dtype=np.int8)
        view = board.reshape(6, 7)
        view[enc[0] > 0.5] = player
        view[enc[1] > 0.5] = -player
        return board

    def legal_mask(self, board_flat: np.ndarray) -> np.ndarray:
        arr = np.asarray(board_flat).reshape(6, 7)
        mask = np.zeros(7, dtype=np.float32)
        for col in range(7):
            if arr[5, col] == 0:
                mask[col] = 1.0
        return mask


class HexEncoder(GameEncoder):
    """2-plane encoder matching Rust `Hex::encode_planes_into` (5x5, 25 actions)."""

    def __init__(self, board_size: int = 5):
        self._board_size = board_size

    @property
    def n_channels(self) -> int:
        return 2

    @property
    def board_size(self) -> int:
        return self._board_size

    @property
    def n_actions(self) -> int:
        return self._board_size**2

    def encode(self, board_flat, player):
        bs = self._board_size
        arr = np.asarray(board_flat).reshape(bs, bs)
        enc = np.zeros((2, bs, bs), dtype=np.float32)
        enc[0] = arr == player
        enc[1] = arr == -player
        return enc

    def decode(self, enc, player):
        bs = self._board_size
        board = np.zeros(bs * bs, dtype=np.int8)
        view = board.reshape(bs, bs)
        view[enc[0] > 0.5] = player
        view[enc[1] > 0.5] = -player
        return board


# ════════════════════════════════════════════
# § Encoder Registry
# ════════════════════════════════════════════

ENCODERS = {
    "gomoku7": lambda: GomokuEncoder(board_size=7, win_len=4, variant="gomoku7"),
    "gomoku15": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_free"),
    "gomoku15_free": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_free"),
    "gomoku15_free_fair": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_free"),
    "gomoku15_std": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_std"),
    "gomoku15_omok": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_omok"),
    "gomoku15_renju": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_renju"),
    "gomoku15_caro": lambda: GomokuEncoder(board_size=15, win_len=5, variant="gomoku15_caro"),
    "go9": lambda: GoEncoder(board_size=9),
    "go9_cn": lambda: GoEncoder(board_size=9),
    "go9_jp": lambda: GoEncoder(board_size=9),
    "go9_kr": lambda: GoEncoder(board_size=9),
    "go13": lambda: GoEncoder(board_size=13),
    "go13_cn": lambda: GoEncoder(board_size=13),
    "go13_jp": lambda: GoEncoder(board_size=13),
    "go13_kr": lambda: GoEncoder(board_size=13),
    "go19": lambda: GoEncoder(board_size=19),
    "go19_cn": lambda: GoEncoder(board_size=19),
    "go19_jp": lambda: GoEncoder(board_size=19),
    "go19_kr": lambda: GoEncoder(board_size=19),
    "chess": lambda: ChessEncoder(),
    "chess960": lambda: ChessEncoder(),
    "tictactoe": lambda: GomokuEncoder(board_size=3, win_len=3, variant="tictactoe"),
    "othello6": lambda: OthelloEncoder(board_size=6),
    "othello8": lambda: OthelloEncoder(board_size=8),
    "gravity_connect4": lambda: Connect4Encoder(),
    "hex5": lambda: HexEncoder(board_size=5),
}


def get_encoder(game_name: str) -> GameEncoder:
    """Get encoder by game name. Raises KeyError if not found."""
    if game_name not in ENCODERS:
        raise KeyError(f"Unknown game: {game_name}. Available: {list(ENCODERS.keys())}")
    return ENCODERS[game_name]()


# ════════════════════════════════════════════
# § Self-tests
# ════════════════════════════════════════════


def _run_tests():
    print("Testing encoders...")

    # Gomoku encode/decode roundtrip (17-channel history format)
    enc = GomokuEncoder(7, 4)
    board = np.zeros(49, dtype=np.int8)
    board[24] = 1
    board[25] = -1
    t = enc.encode(board, 1)
    assert t.shape == (17, 7, 7), f"Wrong shape: {t.shape}"
    assert t[0, 3, 3] == 1.0, "Current player stone missing"
    assert t[1, 3, 4] == 1.0, "Opponent stone missing"
    assert t[16, 0, 0] == 1.0, "Color plane missing"
    b2 = enc.decode(t, 1)
    assert b2[24] == 1 and b2[25] == -1, f"Roundtrip failed: {b2[24]}, {b2[25]}"
    print("  [PASS] GomokuEncoder 7×7 roundtrip")

    # Gomoku 15×15
    enc15 = GomokuEncoder(15, 5)
    assert enc15.n_channels == 17 and enc15.n_actions == 225
    board15 = np.zeros(225, dtype=np.int8)
    board15[112] = 1
    t15 = enc15.encode(board15, 1)
    b15 = enc15.decode(t15, 1)
    assert b15[112] == 1
    print("  [PASS] GomokuEncoder 15×15 roundtrip")

    # Gomoku heuristic prior
    board[21] = 1
    board[22] = 1
    board[23] = 1  # 3-in-a-row
    prior = enc.heuristic_prior(board, 1)
    assert prior.shape == (49,)
    board2 = np.zeros(49, dtype=np.int8)
    board2[21] = 1
    board2[22] = 1
    board2[23] = 1
    prior2 = enc.heuristic_prior(board2, 1)
    best = np.argmax(prior2)
    assert best == 24 or best == 20, f"Expected winning move, got {best}"
    print("  [PASS] GomokuEncoder heuristic prior")

    # Fast leaf value
    lv = enc.fast_leaf_value(board2, 23, 1)
    assert lv > 0.5, f"Should detect strong threat, got {lv}"
    print("  [PASS] GomokuEncoder fast_leaf_value")

    # Go encoder (17-channel history format)
    go_enc = GoEncoder(9)
    assert go_enc.n_channels == 17 and go_enc.n_actions == 82
    go_board = np.zeros(81, dtype=np.int8)
    go_board[40] = 1
    go_board[41] = -1
    gt = go_enc.encode(go_board, 1)
    assert gt.shape == (17, 9, 9)
    assert gt[0, 4, 4] == 1.0 and gt[1, 4, 5] == 1.0 and gt[16, 0, 0] == 1.0
    gb = go_enc.decode(gt, 1)
    assert gb[40] == 1 and gb[41] == -1, "Go roundtrip failed"
    print("  [PASS] GoEncoder 9×9 roundtrip")

    # Go liberty helper
    go_b2 = np.zeros(81, dtype=np.int8)
    go_b2[40] = 1  # center of 9×9
    assert go_enc._count_liberties(go_b2, 40, 1) == 4, "Center stone should have 4 libs"
    print("  [PASS] GoEncoder liberty counting")

    # Chess encoder
    ch_enc = ChessEncoder()
    assert ch_enc.n_channels == 36 and ch_enc.n_actions == 4672
    ch_board = np.zeros(64, dtype=np.int8)
    ch_board[0] = 4  # white rook at a1
    ch_board[63] = -4  # black rook at h8
    ct = ch_enc.encode(ch_board, 1)
    assert ct.shape == (36, 8, 8)
    cb = ch_enc.decode(ct, 1)
    assert cb[0] == 4 and cb[63] == -4, f"Chess roundtrip failed"
    print("  [PASS] ChessEncoder 8×8 roundtrip")

    # Registry
    for name in ENCODERS:
        e = get_encoder(name)
        assert isinstance(e, GameEncoder)
    print("  [PASS] Encoder registry")

    print(f"\n[ALL PASS] 8 encoder tests passed.")


if __name__ == "__main__":
    _run_tests()
