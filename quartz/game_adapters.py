"""Local game adapters used by training, arena evaluation, and play GUI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quartz.selfplay_runtime import (
    _invoke_encode_chess_fen as _invoke_encode_chess_fen_impl,
    encode_chess_fen as _encode_chess_fen_impl,
)
from quartz.selfplay_runtime import initial_chess_fen as _initial_chess_fen_impl
from quartz.selfplay_runtime import is_chess_game as _is_chess_game_impl
from quartz.selfplay_runtime import is_go_game as _is_go_game_impl
from quartz.training_catalog import GOMOKU15_VARIANTS, STANDARD_CHESS_FEN


DEFAULT_CHESS_POLICY_ACTIONS = 4672
DEFAULT_STANDARD_CHESS_FEN = STANDARD_CHESS_FEN


def _default_is_chess_game(game_name):
    return bool(_is_chess_game_impl(game_name))


def _default_is_go_game(game_name):
    return bool(_is_go_game_impl(game_name))


def _default_initial_chess_fen(cfg):
    return _initial_chess_fen_impl(cfg, standard_chess_fen=DEFAULT_STANDARD_CHESS_FEN)


def _default_encode_chess_fen(fen, *, history_hashes=None, board_history=None, chess960=True):
    return _encode_chess_fen_impl(
        fen,
        history_hashes=history_hashes,
        board_history=board_history,
        chess960=chess960,
    )


def _default_gomoku15_variants():
    return set(GOMOKU15_VARIANTS)


def _encode_board_fallback(cfg, board_flat, player):
    bs = int(cfg["board"])
    n2 = bs * bs
    ch = int(cfg.get("ch", 17))
    enc = np.zeros((ch, bs, bs), dtype=np.float32)
    # [OPT] Vectorized board encoding
    board_arr = np.asarray(board_flat, dtype=np.int8).ravel()[:n2]
    my_val = np.int8(player)
    enc[0].ravel()[: len(board_arr)] = (board_arr == my_val).astype(np.float32)
    opp_mask = (board_arr != 0) & (board_arr != my_val)
    enc[1].ravel()[: len(board_arr)] = opp_mask.astype(np.float32)
    if player == 1:
        enc[ch - 1] = 1.0
    return enc


@dataclass(frozen=True)
class GameAdapterRuntimeHooks:
    is_chess_game: object
    is_go_game: object
    initial_chess_fen: object
    encode_chess_fen: object
    gomoku15_variants: object
    chess_policy_actions: int = DEFAULT_CHESS_POLICY_ACTIONS
    gomoku_adapter_cls: object | None = None
    go_adapter_cls: object | None = None
    tictactoe_adapter_cls: object | None = None
    chess_adapter_cls: object | None = None


class GomokuGameAdapter:
    """Flat-board adapter for gomoku-style games and variants."""

    def __init__(self, board_size=7, win_len=4, encoder=None, variant="gomoku7"):
        self._bs = board_size
        self._wl = win_len
        self._variant = variant
        self._board = [0] * (board_size * board_size)
        self._player = 1
        self._terminal = False
        self._outcome = None
        self._encoder = encoder
        self._ch = encoder.n_channels if encoder else 3

    def clone(self):
        g = GomokuGameAdapter(self._bs, self._wl, self._encoder, self._variant)
        g._board = self._board[:]
        g._player = self._player
        g._terminal = self._terminal
        g._outcome = self._outcome
        return g

    def _line_count(self, action, dr, dc):
        r0, c0 = action // self._bs, action % self._bs
        cnt = 1
        for sign in (1, -1):
            nr, nc = r0 + sign * dr, c0 + sign * dc
            while (
                0 <= nr < self._bs
                and 0 <= nc < self._bs
                and self._board[nr * self._bs + nc] == self._player
            ):
                cnt += 1
                nr += sign * dr
                nc += sign * dc
        return cnt

    def _line_ends(self, action, dr, dc):
        r0, c0 = action // self._bs, action % self._bs
        stone = self._player
        forward = backward = 0

        nr, nc = r0 + dr, c0 + dc
        while (
            0 <= nr < self._bs
            and 0 <= nc < self._bs
            and self._board[nr * self._bs + nc] == stone
        ):
            forward += 1
            nr += dr
            nc += dc
        forward_blocked = (
            not (0 <= nr < self._bs and 0 <= nc < self._bs)
            or self._board[nr * self._bs + nc] == -stone
        )

        nr, nc = r0 - dr, c0 - dc
        while (
            0 <= nr < self._bs
            and 0 <= nc < self._bs
            and self._board[nr * self._bs + nc] == stone
        ):
            backward += 1
            nr -= dr
            nc -= dc
        backward_blocked = (
            not (0 <= nr < self._bs and 0 <= nc < self._bs)
            or self._board[nr * self._bs + nc] == -stone
        )

        return 1 + forward + backward, forward_blocked, backward_blocked

    def _is_winning_move(self, action):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cnt, forward_blocked, backward_blocked = self._line_ends(action, dr, dc)
            if self._variant == "gomoku15_std":
                if cnt == self._wl:
                    return True
                continue
            if self._variant in {"gomoku15_omok", "gomoku15_renju"}:
                if self._player == 1:
                    if cnt == self._wl:
                        return True
                elif cnt >= self._wl:
                    return True
                continue
            if self._variant == "gomoku15_caro":
                if cnt == self._wl and not (forward_blocked and backward_blocked):
                    return True
                continue
            if cnt >= self._wl:
                return True
        return False

    def _cell_at(self, board, r, c):
        if 0 <= r < self._bs and 0 <= c < self._bs:
            return board[r * self._bs + c]
        return 3  # off-board sentinel

    def _black_run_extents(self, board, r, c, dr, dc):
        fwd = 0
        nr, nc = r + dr, c + dc
        while 0 <= nr < self._bs and 0 <= nc < self._bs and board[nr * self._bs + nc] == 1:
            fwd += 1
            nr += dr
            nc += dc
        bwd = 0
        br, bc = r - dr, c - dc
        while 0 <= br < self._bs and 0 <= bc < self._bs and board[br * self._bs + bc] == 1:
            bwd += 1
            br -= dr
            bc -= dc
        return bwd, fwd

    def _is_renju_forbidden_on_board(self, board, pos, depth=0):
        if depth >= self._bs * self._bs or pos < 0 or pos >= self._bs * self._bs or board[pos] != 0:
            return False
        r, c = divmod(pos, self._bs)
        dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
        board[pos] = 1
        try:
            run_lens = []
            for dr, dc in dirs:
                bwd, fwd = self._black_run_extents(board, r, c, dr, dc)
                run_lens.append(1 + bwd + fwd)
            if any(length == self._wl for length in run_lens):
                return False
            if any(length > self._wl for length in run_lens):
                return True

            has_four = [False] * 4
            total_fours = 0
            for d_idx, (dr, dc) in enumerate(dirs):
                five_steps = []
                for step in range(-4, 5):
                    if step == 0:
                        continue
                    er, ec = r + step * dr, c + step * dc
                    if not (0 <= er < self._bs and 0 <= ec < self._bs):
                        continue
                    ep = er * self._bs + ec
                    if board[ep] != 0:
                        continue
                    board[ep] = 1
                    bwd, fwd = self._black_run_extents(board, r, c, dr, dc)
                    forms_exact_five = (1 + bwd + fwd) == self._wl
                    board[ep] = 0
                    if forms_exact_five:
                        five_steps.append(step)
                if len(five_steps) == 0:
                    dir_fours = 0
                elif len(five_steps) == 1:
                    dir_fours = 1
                elif len(five_steps) == 2 and abs(five_steps[1] - five_steps[0]) == 5:
                    dir_fours = 1
                else:
                    dir_fours = 2
                if dir_fours > 0:
                    has_four[d_idx] = True
                    total_fours += dir_fours
                    if total_fours >= 2:
                        return True

            active_threes = 0
            for d_idx, (dr, dc) in enumerate(dirs):
                if has_four[d_idx]:
                    continue
                dir_active = False
                for step in range(-4, 5):
                    if step == 0:
                        continue
                    qr, qc = r + step * dr, c + step * dc
                    if not (0 <= qr < self._bs and 0 <= qc < self._bs):
                        continue
                    qp = qr * self._bs + qc
                    if board[qp] != 0:
                        continue
                    board[qp] = 1
                    bwd, fwd = self._black_run_extents(board, r, c, dr, dc)
                    if (1 + bwd + fwd) == 4 and (-bwd <= step <= fwd):
                        left1 = self._cell_at(board, r - (bwd + 1) * dr, c - (bwd + 1) * dc)
                        left2 = self._cell_at(board, r - (bwd + 2) * dr, c - (bwd + 2) * dc)
                        right1 = self._cell_at(board, r + (fwd + 1) * dr, c + (fwd + 1) * dc)
                        right2 = self._cell_at(board, r + (fwd + 2) * dr, c + (fwd + 2) * dc)
                        forms_s4 = (left1 == 0 and left2 != 1 and right1 == 0 and right2 != 1)
                        if forms_s4:
                            for o_idx, (odr, odc) in enumerate(dirs):
                                if o_idx == d_idx:
                                    continue
                                obwd, ofwd = self._black_run_extents(board, qr, qc, odr, odc)
                                if (1 + obwd + ofwd) == self._wl:
                                    forms_s4 = False
                                    break
                    else:
                        forms_s4 = False
                    board[qp] = 0
                    if forms_s4 and not self._is_renju_forbidden_on_board(board, qp, depth + 1):
                        dir_active = True
                        break
                if dir_active:
                    active_threes += 1
                    if active_threes >= 2:
                        return True
            return False
        finally:
            board[pos] = 0

    def _is_omok_black_forbidden(self, pos):
        if pos < 0 or pos >= self._bs * self._bs or self._board[pos] != 0:
            return False
        r, c = divmod(pos, self._bs)
        dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
        lines = []
        run_lens = []
        for dr, dc in dirs:
            v = [3] * 11
            for i in range(11):
                off = i - 5
                nr, nc = r + off * dr, c + off * dc
                if 0 <= nr < self._bs and 0 <= nc < self._bs:
                    p = nr * self._bs + nc
                    v[i] = 1 if p == pos else (1 if self._board[p] == 1 else (2 if self._board[p] == -1 else 0))
            fwd = 0
            for i in range(6, 11):
                if v[i] == 1:
                    fwd += 1
                else:
                    break
            bwd = 0
            for i in range(4, -1, -1):
                if v[i] == 1:
                    bwd += 1
                else:
                    break
            run_lens.append(1 + fwd + bwd)
            lines.append(v)

        if any(length == self._wl for length in run_lens):
            return False
        if any(length > self._wl for length in run_lens):
            return True

        three_count = 0
        for v in lines:
            has_three = False
            for s in range(2, 5):
                if v[s] == 0 and v[s + 1] == 1 and v[s + 2] == 1 and v[s + 3] == 1 and v[s + 4] == 0:
                    if v[s - 1] != 1 and v[s + 5] != 1:
                        has_three = True
                        break
            if not has_three:
                for s in range(1, 5):
                    if v[s] != 0 or v[s + 5] != 0 or v[s - 1] == 1 or v[s + 6] == 1:
                        continue
                    if v[s + 1] == 1 and v[s + 2] == 1 and v[s + 3] == 0 and v[s + 4] == 1:
                        if 5 in (s + 1, s + 2, s + 4):
                            has_three = True
                            break
                    if v[s + 1] == 1 and v[s + 2] == 0 and v[s + 3] == 1 and v[s + 4] == 1:
                        if 5 in (s + 1, s + 3, s + 4):
                            has_three = True
                            break
            if has_three:
                three_count += 1
                if three_count >= 2:
                    return True
        return False

    @staticmethod
    def _has_black_within_4(board, bs, pos):
        r, c = divmod(pos, bs)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for sign in (-1, 1):
                nr, nc = r + sign * dr, c + sign * dc
                for _ in range(4):
                    if not (0 <= nr < bs and 0 <= nc < bs):
                        break
                    if board[nr * bs + nc] == 1:
                        return True
                    nr += sign * dr
                    nc += sign * dc
        return False

    def is_forbidden(self, action):
        if self._player != 1 or action < 0 or action >= self._bs * self._bs:
            return False
        if self._board[action] != 0:
            return False
        if self._variant == "gomoku15_renju":
            if not self._has_black_within_4(self._board, self._bs, action):
                return False
            return self._is_renju_forbidden_on_board(self._board[:], action, 0)
        if self._variant == "gomoku15_omok":
            if not self._has_black_within_4(self._board, self._bs, action):
                return False
            return self._is_omok_black_forbidden(action)
        return False

    def apply_move(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Gomoku move must be int, got {type(action).__name__}")
        action = int(action)
        if self._terminal:
            raise ValueError("cannot apply move to terminal Gomoku state")
        if action < 0 or action >= self._bs * self._bs or self._board[action] != 0:
            raise ValueError(f"illegal Gomoku move: {action}")
        if self.is_forbidden(action):
            raise ValueError(f"forbidden Black move at {action} under {self._variant}")
        self._board[action] = self._player
        if self._is_winning_move(action):
            self._terminal = True
            self._outcome = 1.0 if self._player == 1 else -1.0
            self._player = -self._player
            return
        move_limit = 200 if self._variant == "gomoku15_renju" else self._bs * self._bs
        played = sum(1 for value in self._board if value != 0)
        if played >= move_limit or not any(b == 0 for b in self._board):
            self._terminal = True
            self._outcome = 0.0
        self._player = -self._player

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def current_player(self):
        return 0 if self._player == 1 else 1

    def legal_moves(self):
        if self._terminal:
            return []
        empties = [i for i, value in enumerate(self._board) if value == 0]
        if self._player == 1 and self._variant == "gomoku15_renju":
            work = self._board[:]
            bs = self._bs
            return [
                i
                for i in empties
                if not (
                    self._has_black_within_4(work, bs, i)
                    and self._is_renju_forbidden_on_board(work, i, 0)
                )
            ]
        if self._player == 1 and self._variant == "gomoku15_omok":
            return [i for i in empties if not self.is_forbidden(i)]
        return empties

    def _encode(self):
        if self._encoder is not None:
            return self._encoder.encode(
                np.array(self._board, dtype=np.int8), self._player
            )
        enc = np.zeros((self._ch, self._bs, self._bs), dtype=np.float32)
        for i in range(self._bs * self._bs):
            r, c = i // self._bs, i % self._bs
            if self._board[i] == self._player:
                enc[0, r, c] = 1.0
            elif self._board[i] != 0:
                enc[1, r, c] = 1.0
        if self._ch >= 3 and self._player == 1:
            enc[2] = 1.0
        return enc


class TicTacToeGameAdapter:
    def __init__(self, encoder=None):
        self._bs = 3
        self._board = [0] * 9
        self._player = 1
        self._terminal = False
        self._outcome = None
        self._encoder = encoder

    def clone(self):
        g = TicTacToeGameAdapter(self._encoder)
        g._board = self._board[:]
        g._player = self._player
        g._terminal = self._terminal
        g._outcome = self._outcome
        return g

    def apply_move(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Gomoku move must be int, got {type(action).__name__}")
        action = int(action)
        if self._terminal:
            raise ValueError("cannot apply move to terminal TicTacToe state")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"invalid TicTacToe move type: {action!r}")
        idx = int(action)
        if idx < 0 or idx >= 9 or self._board[idx] != 0:
            raise ValueError(f"illegal TicTacToe move: {idx}")
        self._board[idx] = self._player
        lines = (
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6),
        )
        for a, b, c in lines:
            if (
                self._board[a] != 0
                and self._board[a] == self._board[b] == self._board[c]
            ):
                self._terminal = True
                self._outcome = 1.0 if self._player == 1 else -1.0
                self._player = -self._player
                return
        if not any(v == 0 for v in self._board):
            self._terminal = True
            self._outcome = 0.0
        self._player = -self._player

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def current_player(self):
        return 0 if self._player == 1 else 1

    def legal_moves(self):
        if self._terminal:
            return []
        return [i for i, value in enumerate(self._board) if value == 0]

    def _encode(self):
        if self._encoder is not None:
            return self._encoder.encode(
                np.array(self._board, dtype=np.int8), self._player
            )
        enc = np.zeros((3, 3, 3), dtype=np.float32)
        for i, value in enumerate(self._board):
            r, c = divmod(i, 3)
            if value == self._player:
                enc[0, r, c] = 1.0
            elif value != 0:
                enc[1, r, c] = 1.0
        if self._player == 1:
            enc[2] = 1.0
        return enc


class GoGameAdapter:
    """Local Go state used by training/eval for configurable Go rulesets."""

    def __init__(
        self,
        board_size=9,
        komi=7.5,
        encoder=None,
        scoring="area",
        allow_suicide=False,
        ruleset="chinese",
        _encode_board_fn=None,
    ):
        self._bs = board_size
        self._board = [0] * (board_size * board_size)
        self._player = 1
        self._passes = 0
        self._ko_point = None
        self._terminal = False
        self._outcome = None
        self._komi = komi
        self._encoder = encoder
        self._scoring = scoring
        self._allow_suicide = allow_suicide
        self._ruleset = ruleset
        self._black_caps = 0
        self._white_caps = 0
        self._cycle_terminal = False
        self._history_hashes = {self._position_hash()}
        self._void_result = False
        self._encode_board_fn = _encode_board_fn or _encode_board_fallback

    def clone(self):
        g = GoGameAdapter(
            self._bs,
            self._komi,
            self._encoder,
            scoring=self._scoring,
            allow_suicide=self._allow_suicide,
            ruleset=self._ruleset,
            _encode_board_fn=self._encode_board_fn,
        )
        g._board = self._board[:]
        g._player = self._player
        g._passes = self._passes
        g._ko_point = self._ko_point
        g._terminal = self._terminal
        g._outcome = self._outcome
        g._black_caps = self._black_caps
        g._white_caps = self._white_caps
        g._cycle_terminal = self._cycle_terminal
        g._history_hashes = set(self._history_hashes)
        g._void_result = self._void_result
        return g

    def _position_hash(self, board=None, player=None):
        state_board = tuple(self._board if board is None else board)
        state_player = self._player if player is None else player
        return (state_board, state_player)

    def _neighbors(self, pos):
        r, c = divmod(pos, self._bs)
        if r > 0:
            yield pos - self._bs
        if r + 1 < self._bs:
            yield pos + self._bs
        if c > 0:
            yield pos - 1
        if c + 1 < self._bs:
            yield pos + 1

    def _group_and_liberties(self, board, pos):
        color = board[pos]
        if color == 0:
            return [], set()
        group = []
        liberties = set()
        stack = [pos]
        visited = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            group.append(cur)
            for nb in self._neighbors(cur):
                if board[nb] == 0:
                    liberties.add(nb)
                elif board[nb] == color and nb not in visited:
                    stack.append(nb)
        return group, liberties

    def _is_legal(self, pos):
        if self._cycle_terminal or self._terminal:
            return False
        if pos < 0 or pos >= len(self._board):
            return False
        if self._board[pos] != 0:
            return False
        if self._ko_point == pos:
            return False
        board = self._board[:]
        board[pos] = self._player
        opp = -self._player
        captured = 0
        for nb in self._neighbors(pos):
            if board[nb] == opp:
                group, liberties = self._group_and_liberties(board, nb)
                if not liberties:
                    captured += len(group)
                    for stone in group:
                        board[stone] = 0
        _, liberties = self._group_and_liberties(board, pos)
        if not (liberties or captured > 0 or self._allow_suicide):
            return False
        if self._ruleset == "chinese":
            next_player = -self._player
            if (
                self._position_hash(board=board, player=next_player)
                in self._history_hashes
            ):
                return False
        return True

    def _score(self):
        if self._scoring == "area":
            black = 0.0
            white = self._komi
            visited = set()
            for pos, value in enumerate(self._board):
                if value == 1:
                    black += 1.0
                elif value == -1:
                    white += 1.0
                elif pos not in visited:
                    region = []
                    owners = set()
                    stack = [pos]
                    while stack:
                        cur = stack.pop()
                        if cur in visited or self._board[cur] != 0:
                            continue
                        visited.add(cur)
                        region.append(cur)
                        for nb in self._neighbors(cur):
                            if self._board[nb] == 0:
                                stack.append(nb)
                            else:
                                owners.add(self._board[nb])
                    if owners == {1}:
                        black += float(len(region))
                    elif owners == {-1}:
                        white += float(len(region))
            return black, white

        board = self._board[:]
        black = float(self._black_caps)
        white = float(self._white_caps) + self._komi

        def classify_empty_regions(state_board):
            region_ids = {}
            owners = []
            for pos, value in enumerate(state_board):
                if value != 0 or pos in region_ids:
                    continue
                rid = len(owners)
                stack = [pos]
                region_ids[pos] = rid
                border = set()
                while stack:
                    cur = stack.pop()
                    for nb in self._neighbors(cur):
                        if state_board[nb] == 0 and nb not in region_ids:
                            region_ids[nb] = rid
                            stack.append(nb)
                        elif state_board[nb] != 0:
                            border.add(state_board[nb])
                if border == {1}:
                    owners.append(1)
                elif border == {-1}:
                    owners.append(-1)
                else:
                    owners.append(0)
            return region_ids, owners

        if self._ruleset in {"japanese", "korean"}:
            n2 = self._bs * self._bs
            while True:
                # 1. Connected stone groups and liberty counts.
                group_id = [-1] * n2
                group_color = []
                group_size = []
                group_libs = []
                for pos, color in enumerate(board):
                    if color == 0 or group_id[pos] != -1:
                        continue
                    gid = len(group_color)
                    group_color.append(color)
                    stack = [pos]
                    group_id[pos] = gid
                    sz = 0
                    libs = set()
                    while stack:
                        cur = stack.pop()
                        sz += 1
                        for nb in self._neighbors(cur):
                            if board[nb] == color and group_id[nb] == -1:
                                group_id[nb] = gid
                                stack.append(nb)
                            elif board[nb] == 0:
                                libs.add(nb)
                    group_size.append(sz)
                    group_libs.append(len(libs))

                # 2. Empty regions and private eyes per stone group.
                region_ids, owners = classify_empty_regions(board)
                region_size = [0] * len(owners)
                for pos, rid in region_ids.items():
                    region_size[rid] += 1
                group_private_eyes = [0] * len(group_color)
                region_cells = [[] for _ in range(len(owners))]
                for pos, rid in region_ids.items():
                    region_cells[rid].append(pos)
                for rid, cells in enumerate(region_cells):
                    owner = owners[rid]
                    if owner not in (1, -1):
                        continue
                    is_2x2 = (
                        len(cells) == 4
                        and (max(c // self._bs for c in cells) - min(c // self._bs for c in cells) == 1)
                        and (max(c % self._bs for c in cells) - min(c % self._bs for c in cells) == 1)
                    )
                    pts = 2 if len(cells) >= 4 and not is_2x2 else 1
                    adj_groups = set()
                    for cell in cells:
                        for nb in self._neighbors(cell):
                            gid = group_id[nb]
                            if gid != -1 and group_color[gid] == owner:
                                adj_groups.add(gid)
                    for gid in adj_groups:
                        group_private_eyes[gid] += pts

                # 3. Pocket-enclosure & seki-safe dead-group cleanup.
                removed_any = False
                for color in (1, -1):
                    opp = -color
                    p_vis = set()
                    for start in range(n2):
                        if board[start] == opp or start in p_vis:
                            continue
                        stack = [start]
                        p_vis.add(start)
                        pocket = []
                        stones = []
                        c_groups = set()
                        opp_groups = set()
                        while stack:
                            cur = stack.pop()
                            pocket.append(cur)
                            if board[cur] == color:
                                stones.append(cur)
                                c_groups.add(group_id[cur])
                            for nb in self._neighbors(cur):
                                if board[nb] == opp:
                                    opp_groups.add(group_id[nb])
                                elif nb not in p_vis:
                                    p_vis.add(nb)
                                    stack.append(nb)
                        if not stones or not opp_groups:
                            continue
                        max_c_libs = max(group_libs[g] for g in c_groups)
                        total_opp_stones = sum(group_size[g] for g in opp_groups)

                        e_vis = set()
                        private_eyes = 0
                        contested_empty = 0
                        for cell in pocket:
                            if board[cell] != 0 or cell in e_vis:
                                continue
                            stack = [cell]
                            e_vis.add(cell)
                            e_sz = 0
                            e_cells = []
                            touches_opp = False
                            while stack:
                                ec = stack.pop()
                                e_sz += 1
                                e_cells.append(ec)
                                for nb in self._neighbors(ec):
                                    if board[nb] == opp:
                                        touches_opp = True
                                    elif board[nb] == 0 and nb not in e_vis:
                                        e_vis.add(nb)
                                        stack.append(nb)
                            if touches_opp:
                                contested_empty += e_sz
                            else:
                                # Exclude 2x2 square (yonmoku-nakade, unconditionally 1 eye)
                                r_vals = [q // self._bs for q in e_cells]
                                c_vals = [q % self._bs for q in e_cells]
                                is_2x2 = (
                                    e_sz == 4
                                    and (max(r_vals) - min(r_vals) == 1)
                                    and (max(c_vals) - min(c_vals) == 1)
                                )
                                private_eyes += 2 if (e_sz >= 4 and not is_2x2) else 1

                        if private_eyes >= 2:
                            continue

                        is_seki_risk = (
                            contested_empty > 0 or private_eyes == 0
                        ) and any(
                            group_private_eyes[og] < 2
                            and group_libs[og] <= max(max_c_libs, 2)
                            for og in opp_groups
                        )
                        if is_seki_risk:
                            continue

                        all_opp_strong = all(
                            group_libs[og] >= 3 or group_private_eyes[og] >= 2
                            for og in opp_groups
                        )
                        sealed_dead = contested_empty == 0
                        hopeless_throwin = (
                            private_eyes < 2
                            and all_opp_strong
                            and len(stones) <= 4
                            and len(stones) < total_opp_stones
                            and (private_eyes == 0 or len(stones) + contested_empty <= 4)
                        )
                        if sealed_dead or hopeless_throwin:
                            removed_any = True
                            for stone in stones:
                                board[stone] = 0
                            if color == 1:
                                white += float(len(stones))
                            else:
                                black += float(len(stones))
                if not removed_any:
                    break

        visited = set()
        for pos, value in enumerate(board):
            if value != 0 or pos in visited:
                continue
            region = []
            owners = set()
            stack = [pos]
            while stack:
                cur = stack.pop()
                if cur in visited or board[cur] != 0:
                    continue
                visited.add(cur)
                region.append(cur)
                for nb in self._neighbors(cur):
                    if board[nb] == 0:
                        stack.append(nb)
                    else:
                        owners.add(board[nb])
            if owners == {1}:
                black += float(len(region))
            elif owners == {-1}:
                white += float(len(region))
        return black, white

    def apply_move(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Gomoku move must be int, got {type(action).__name__}")
        action = int(action)
        if self._terminal:
            raise ValueError("cannot apply move to terminal Go state")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"invalid Go move type: {action!r}")
        action = int(action)
        pass_action = self._bs * self._bs
        if action < 0 or action > pass_action:
            raise ValueError(f"Go move out of range: {action}")
        if action != pass_action and not self._is_legal(action):
            raise ValueError(f"illegal Go move: {action}")
        if action == pass_action:
            self._passes += 1
            self._ko_point = None
            self._player = -self._player
            if (
                self._ruleset in {"japanese", "korean"}
                and self._passes < 2
                and self._position_hash() in self._history_hashes
            ):
                self._cycle_terminal = True
            self._history_hashes.add(self._position_hash())
        else:
            self._passes = 0
            self._board[action] = self._player
            opp = -self._player
            captured_points = []
            for nb in self._neighbors(action):
                if self._board[nb] == opp:
                    group, liberties = self._group_and_liberties(self._board, nb)
                    if not liberties:
                        captured_points.extend(group)
            for stone in captured_points:
                self._board[stone] = 0
            if captured_points:
                if self._player == 1:
                    self._black_caps += len(captured_points)
                else:
                    self._white_caps += len(captured_points)
            group, liberties = self._group_and_liberties(self._board, action)
            self._ko_point = None
            if len(group) == 1 and len(captured_points) == 1 and len(liberties) == 1:
                self._ko_point = captured_points[0]
            if not liberties:
                if self._allow_suicide:
                    for stone in group:
                        self._board[stone] = 0
                    if self._player == 1:
                        self._white_caps += len(group)
                    else:
                        self._black_caps += len(group)
                else:
                    raise ValueError(f"illegal suicide move at {action}")
            self._player = -self._player
            if (
                self._ruleset in {"japanese", "korean"}
                and self._position_hash() in self._history_hashes
            ):
                self._cycle_terminal = True
            self._history_hashes.add(self._position_hash())
        if self._passes >= 2 or self._cycle_terminal:
            self._terminal = True
            if self._cycle_terminal:
                self._void_result = self._ruleset == "japanese"
                self._outcome = None if self._void_result else 0.0
            else:
                self._void_result = False
                black, white = self._score()
                if black > white:
                    self._outcome = 1.0
                elif white > black:
                    self._outcome = -1.0
                else:
                    self._outcome = 0.0

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def is_void_result(self):
        return self._terminal and self._void_result

    def current_player(self):
        return 0 if self._player == 1 else 1

    def legal_moves(self):
        if self._terminal:
            return []
        moves = [
            i for i, value in enumerate(self._board) if value == 0 and self._is_legal(i)
        ]
        moves.append(self._bs * self._bs)
        return moves

    def _encode(self):
        if self._encoder is not None:
            return self._encoder.encode(
                np.array(self._board, dtype=np.int8), self._player
            )
        return self._encode_board_fn(
            {"board": self._bs, "ch": 17},
            np.array(self._board, dtype=np.int8),
            self._player,
        )


class ChessEvaluationAdapter:
    """Engine-driven chess state for evaluator matches."""

    supports_random_baseline = False

    def __init__(
        self,
        actions=DEFAULT_CHESS_POLICY_ACTIONS,
        encoder=None,
        start_fen=DEFAULT_STANDARD_CHESS_FEN,
        _encode_chess_fen_fn=None,
    ):
        self._actions = actions
        self._encoder = encoder
        self._fen = start_fen
        self._chess_history_hashes = None
        self._chess_board_history = []
        self._terminal = False
        self._outcome = None
        self._encode_chess_fen_fn = _encode_chess_fen_fn or _default_encode_chess_fen

    def clone(self):
        g = ChessEvaluationAdapter(
            self._actions,
            self._encoder,
            self._fen,
            _encode_chess_fen_fn=self._encode_chess_fen_fn,
        )
        g._chess_history_hashes = (
            list(self._chess_history_hashes)
            if self._chess_history_hashes is not None
            else None
        )
        g._chess_board_history = list(self._chess_board_history)
        g._terminal = self._terminal
        g._outcome = self._outcome
        return g

    def _side_part(self):
        parts = self._fen.split()
        return parts[1] if len(parts) >= 2 else "w"

    def current_player(self):
        return 1 if self._side_part() == "w" else 0

    def legal_moves(self):
        if self._terminal:
            return []
        return list(range(self._actions))

    def apply_engine_meta(self, action, meta):
        if meta.get("terminal", False):
            self._terminal = True
            self._outcome = float(meta.get("outcome_for_black", 0.0))
            return True
        new_fen = meta.get("result_fen", "")
        if not new_fen or new_fen == self._fen:
            return False
        self._chess_board_history.append(self._fen)
        if len(self._chess_board_history) > 7:
            del self._chess_board_history[:-7]
        self._fen = new_fen
        history_hashes = meta.get("result_history_hashes")
        if history_hashes is not None:
            self._chess_history_hashes = [int(v) for v in history_hashes]
        else:
            self._chess_history_hashes = None
        return True

    def apply_move(self, action):
        raise RuntimeError("Chess evaluator requires engine-provided state transitions")

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def _encode(self):
        fn = self._encode_chess_fen_fn
        if fn is _default_encode_chess_fen or fn is _encode_chess_fen_impl:
            return fn(
                self._fen,
                history_hashes=self._chess_history_hashes,
                board_history=self._chess_board_history,
            )
        return _invoke_encode_chess_fen_impl(
            fn,
            self._fen,
            history_hashes=self._chess_history_hashes,
            board_history=self._chess_board_history,
        )


class OthelloGameAdapter:
    """Exact Othello/Reversi adapter (6x6 or 8x8) matching Rust `Othello<N>`."""

    def __init__(self, board_size=8, encoder=None):
        if board_size not in (6, 8):
            raise ValueError(f"Othello board_size must be 6 or 8, got {board_size}")
        self._bs = board_size
        self._board = [0] * (board_size * board_size)
        mid = board_size // 2
        self._board[(mid - 1) * board_size + (mid - 1)] = -1
        self._board[mid * board_size + mid] = -1
        self._board[(mid - 1) * board_size + mid] = 1
        self._board[mid * board_size + (mid - 1)] = 1
        self._player = 1
        self._passes = 0
        self._terminal = False
        self._outcome = None
        self._encoder = encoder

    def clone(self):
        g = OthelloGameAdapter(self._bs, encoder=self._encoder)
        g._board = self._board[:]
        g._player = self._player
        g._passes = self._passes
        g._terminal = self._terminal
        g._outcome = self._outcome
        return g

    def _flips_for(self, side, idx):
        n = self._bs
        if idx < 0 or idx >= n * n or self._board[idx] != 0:
            return []
        r, c = divmod(idx, n)
        flips = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                line = []
                nr, nc = r + dr, c + dc
                while 0 <= nr < n and 0 <= nc < n and self._board[nr * n + nc] == -side:
                    line.append(nr * n + nc)
                    nr += dr
                    nc += dc
                if line and 0 <= nr < n and 0 <= nc < n and self._board[nr * n + nc] == side:
                    flips.extend(line)
        return flips

    def _has_any_move(self, side):
        n2 = self._bs * self._bs
        return any(bool(self._flips_for(side, i)) for i in range(n2))

    def legal_moves(self):
        if self._terminal:
            return []
        n2 = self._bs * self._bs
        moves = [i for i in range(n2) if self._flips_for(self._player, i)]
        return moves if moves else [n2]

    def apply_move(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Gomoku move must be int, got {type(action).__name__}")
        action = int(action)
        if self._terminal:
            raise ValueError("cannot apply move to terminal Othello state")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"invalid Othello move type: {action!r}")
        mv = int(action)
        n2 = self._bs * self._bs
        if mv == n2:
            if self._has_any_move(self._player):
                raise ValueError("illegal Othello pass when legal placement exists")
            self._passes += 1
            self._player = -self._player
        else:
            flips = self._flips_for(self._player, mv)
            if not flips:
                raise ValueError(f"illegal Othello move: {mv}")
            self._board[mv] = self._player
            for f in flips:
                self._board[f] = self._player
            self._passes = 0
            self._player = -self._player
        if self._passes >= 2 or (not self._has_any_move(1) and not self._has_any_move(-1)):
            self._terminal = True
            diff = sum(self._board)
            self._outcome = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def current_player(self):
        return 0 if self._player == 1 else 1

    def _encode(self):
        if self._encoder is not None:
            return self._encoder.encode(
                np.array(self._board, dtype=np.int8), self._player
            )
        arr = np.asarray(self._board, dtype=np.int8).reshape(self._bs, self._bs)
        enc = np.zeros((4, self._bs, self._bs), dtype=np.float32)
        enc[0] = arr == self._player
        enc[1] = arr == -self._player
        for mv in self.legal_moves():
            if mv < self._bs * self._bs:
                enc[2, mv // self._bs, mv % self._bs] = 1.0
        enc[3] = 1.0 if self._player == 1 else -1.0
        return enc


class Connect4GameAdapter:
    """Standard 7x6 gravity Connect4 adapter matching Rust `Gravity`."""

    def __init__(self, encoder=None):
        self._board = [0] * 42
        self._height = [0] * 7
        self._player = 1
        self._ply = 0
        self._won = 0
        self._terminal = False
        self._outcome = None
        self._encoder = encoder

    def clone(self):
        g = Connect4GameAdapter(encoder=self._encoder)
        g._board = self._board[:]
        g._height = self._height[:]
        g._player = self._player
        g._ply = self._ply
        g._won = self._won
        g._terminal = self._terminal
        g._outcome = self._outcome
        return g

    def _four(self, x, y, c):
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            n = 1
            for sign in (-1, 1):
                for k in range(1, 4):
                    a = x + sign * k * dx
                    b = y + sign * k * dy
                    if not (0 <= a < 7 and 0 <= b < 6) or self._board[b * 7 + a] != c:
                        break
                    n += 1
            if n >= 4:
                return True
        return False

    def legal_moves(self):
        if self._terminal:
            return []
        return [c for c in range(7) if self._height[c] < 6]

    def apply_move(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Connect4 move must be int, got {type(action).__name__}")
        action = int(action)
        if self._terminal:
            raise ValueError("cannot apply move to terminal Connect4 state")
        col = int(action)
        if col < 0 or col >= 7 or self._height[col] >= 6:
            raise ValueError(f"illegal Connect4 move: {col}")
        row = self._height[col]
        self._board[row * 7 + col] = self._player
        self._height[col] += 1
        self._ply += 1
        if self._four(col, row, self._player):
            self._won = self._player
            self._terminal = True
            self._outcome = 1.0 if self._player == 1 else -1.0
        elif self._ply == 42:
            self._terminal = True
            self._outcome = 0.0
        self._player = -self._player

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def current_player(self):
        return 0 if self._player == 1 else 1

    def _encode(self):
        if self._encoder is not None:
            return self._encoder.encode(
                np.array(self._board, dtype=np.int8), self._player
            )
        arr = np.asarray(self._board, dtype=np.int8).reshape(6, 7)
        enc = np.zeros((2, 6, 7), dtype=np.float32)
        enc[0] = arr == self._player
        enc[1] = arr == -self._player
        return enc


class HexGameAdapter:
    """5x5 Hex adapter (no swap; Black top-bottom, White left-right) matching Rust `Hex`."""

    def __init__(self, board_size=5, encoder=None):
        self._bs = board_size
        self._board = [0] * (board_size * board_size)
        self._player = 1
        self._won = 0
        self._terminal = False
        self._outcome = None
        self._encoder = encoder

    def clone(self):
        g = HexGameAdapter(self._bs, encoder=self._encoder)
        g._board = self._board[:]
        g._player = self._player
        g._won = self._won
        g._terminal = self._terminal
        g._outcome = self._outcome
        return g

    def _connected(self, c):
        n = self._bs
        seen = [False] * (n * n)
        stack = []
        for i in range(n):
            k = i if c == 1 else n * i
            if self._board[k] == c:
                seen[k] = True
                stack.append(k)
        while stack:
            k = stack.pop()
            x, y = k % n, k // n
            if (c == 1 and y == n - 1) or (c == -1 and x == n - 1):
                return True
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
                a, b = x + dx, y + dy
                if 0 <= a < n and 0 <= b < n:
                    j = b * n + a
                    if not seen[j] and self._board[j] == c:
                        seen[j] = True
                        stack.append(j)
        return False

    def legal_moves(self):
        if self._terminal:
            return []
        return [i for i, v in enumerate(self._board) if v == 0]

    def apply_move(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Hex move must be int, got {type(action).__name__}")
        action = int(action)
        if self._terminal:
            raise ValueError("cannot apply move to terminal Hex state")
        idx = int(action)
        n2 = self._bs * self._bs
        if idx < 0 or idx >= n2 or self._board[idx] != 0:
            raise ValueError(f"illegal Hex move: {idx}")
        self._board[idx] = self._player
        if self._connected(self._player):
            self._won = self._player
            self._terminal = True
            self._outcome = 1.0 if self._player == 1 else -1.0
        elif all(v != 0 for v in self._board):
            self._terminal = True
            self._outcome = 0.0
        self._player = -self._player

    def is_terminal(self):
        return self._terminal

    def outcome_for_black(self):
        return self._outcome

    def current_player(self):
        return 0 if self._player == 1 else 1

    def _encode(self):
        if self._encoder is not None:
            return self._encoder.encode(
                np.array(self._board, dtype=np.int8), self._player
            )
        arr = np.asarray(self._board, dtype=np.int8).reshape(self._bs, self._bs)
        enc = np.zeros((4, self._bs, self._bs), dtype=np.float32)
        enc[0] = arr == self._player
        enc[1] = arr == -self._player
        for mv in self.legal_moves():
            if mv < self._bs * self._bs:
                enc[2, mv // self._bs, mv % self._bs] = 1.0
        enc[3] = 1.0 if self._player == 1 else -1.0
        return enc


def build_training_game_adapter(cfg, runtime_hooks=None):
    hooks = runtime_hooks or GameAdapterRuntimeHooks(
        is_chess_game=_default_is_chess_game,
        is_go_game=_default_is_go_game,
        initial_chess_fen=_default_initial_chess_fen,
        encode_chess_fen=_default_encode_chess_fen,
        gomoku15_variants=_default_gomoku15_variants(),
        chess_policy_actions=DEFAULT_CHESS_POLICY_ACTIONS,
    )
    gomoku_adapter_cls = hooks.gomoku_adapter_cls or GomokuGameAdapter
    go_adapter_cls = hooks.go_adapter_cls or GoGameAdapter
    tictactoe_adapter_cls = hooks.tictactoe_adapter_cls or TicTacToeGameAdapter
    chess_adapter_cls = hooks.chess_adapter_cls or ChessEvaluationAdapter

    game_name = cfg.get("_name")
    encoder = cfg.get("_encoder")
    if game_name == "tictactoe":
        return tictactoe_adapter_cls(encoder=encoder)
    if game_name == "othello6":
        return OthelloGameAdapter(board_size=6, encoder=encoder)
    if game_name == "othello8":
        return OthelloGameAdapter(board_size=8, encoder=encoder)
    if game_name == "gravity_connect4":
        return Connect4GameAdapter(encoder=encoder)
    if game_name == "hex5":
        return HexGameAdapter(board_size=5, encoder=encoder)
    if hooks.is_chess_game(game_name):
        return chess_adapter_cls(
            actions=cfg.get("actions", hooks.chess_policy_actions),
            encoder=encoder,
            start_fen=hooks.initial_chess_fen(cfg),
            _encode_chess_fen_fn=hooks.encode_chess_fen,
        )
    if hooks.is_go_game(game_name):
        return go_adapter_cls(
            board_size=cfg["board"],
            komi=cfg.get("go_komi", 7.5),
            encoder=encoder,
            scoring=cfg.get("go_scoring", "area"),
            allow_suicide=cfg.get("go_allow_suicide", False),
            ruleset=cfg.get("go_ruleset", "chinese"),
            _encode_board_fn=_encode_board_fallback,
        )
    if game_name in hooks.gomoku15_variants or game_name == "gomoku7":
        return gomoku_adapter_cls(
            board_size=cfg["board"],
            win_len=cfg["win"],
            encoder=encoder,
            variant=game_name,
        )
    raise ValueError(f"No local game adapter for {game_name}")
