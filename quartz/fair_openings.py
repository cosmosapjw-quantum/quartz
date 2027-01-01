"""Fair / balanced opening generator for non-Renju Gomoku modes.

Implements the same Rapfi-inspired two-phase local-box + D4-deduplicated
balance-window algorithm and Pro / Long-Pro geometric templates as
``src/games/gomoku_openings.rs`` so Python evaluation, match runners, and
ablation harnesses share exact fair-opening semantics with the Rust engine.

Explicitly rejects ``gomoku15_renju`` (Renju balances via Black forbidden moves
and RIF swap openings), while supporting every other Gomoku mode:
  - ``gomoku15_free_fair`` (dedicated pre-placed fair-opening Freestyle mode)
  - ``gomoku15`` / ``gomoku15_free`` (optional ``fair_opening=True``)
  - ``gomoku15_std`` (optional ``fair_opening=True``)
  - ``gomoku15_omok`` (optional ``fair_opening=True``)
  - ``gomoku15_caro`` (optional ``fair_opening=True``)
  - ``gomoku7`` (optional ``fair_opening=True``)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

from quartz.game_adapters import GomokuGameAdapter

FAIR_OPENING_ALLOWED_GAMES = frozenset(
    {
        "gomoku7",
        "gomoku15",
        "gomoku15_free",
        "gomoku15_free_fair",
        "gomoku15_std",
        "gomoku15_omok",
        "gomoku15_caro",
    }
)

FAIR_OPENING_DEFAULT_ON_GAMES = frozenset({"gomoku15_free_fair"})
FAIR_OPENING_FORBIDDEN_GAMES = frozenset({"gomoku15_renju", "renju"})
VALID_STYLES = ("local_box_balanced", "pro", "long_pro")
_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def is_fair_opening_supported(game_name: str | None) -> bool:
    return str(game_name or "").strip() in FAIR_OPENING_ALLOWED_GAMES


def validate_fair_opening_option(game_name: str | None, enabled: bool) -> None:
    name = str(game_name or "").strip()
    if not enabled:
        return
    if name in FAIR_OPENING_FORBIDDEN_GAMES:
        raise ValueError(
            f"fair_opening cannot be enabled for {name!r}: Renju mode is excluded by rule"
        )
    if name not in FAIR_OPENING_ALLOWED_GAMES:
        raise ValueError(
            f"fair_opening is only supported for non-Renju Gomoku modes "
            f"({sorted(FAIR_OPENING_ALLOWED_GAMES)}), got {name!r}"
        )


@dataclass(frozen=True)
class FairOpeningConfig:
    style: str = "local_box_balanced"
    min_plies: int = 3
    max_plies: int = 5
    box_min: int = 4
    box_max: int = 6
    edge_margin: int = 2
    balance_window: float = 0.15
    max_retries: int = 64

    @classmethod
    def for_game(cls, game_name: str, cfg: dict | None = None) -> "FairOpeningConfig":
        cfg = cfg or {}
        is_7 = str(game_name) == "gomoku7"
        style = (
            str(cfg.get("fair_opening_style") or "local_box_balanced").strip().lower()
        )
        if style not in VALID_STYLES:
            raise ValueError(f"unknown fair_opening_style: {style!r}")
        min_plies = int(
            cfg.get("fair_opening_min_plies", 2 if is_7 else 3) or (2 if is_7 else 3)
        )
        max_plies = int(
            cfg.get("fair_opening_max_plies", 3 if is_7 else 5) or (3 if is_7 else 5)
        )
        max_plies = max(min_plies, max_plies)
        return cls(
            style=style,
            min_plies=min_plies,
            max_plies=max_plies,
            box_min=int(
                cfg.get("fair_opening_box_min", 3 if is_7 else 4) or (3 if is_7 else 4)
            ),
            box_max=int(
                cfg.get("fair_opening_box_max", 4 if is_7 else 6) or (4 if is_7 else 6)
            ),
            edge_margin=int(cfg.get("fair_opening_edge_margin", 1 if is_7 else 2)),
            balance_window=float(
                cfg.get("fair_opening_balance_window", 0.18 if is_7 else 0.15)
            ),
            max_retries=int(cfg.get("fair_opening_max_retries", 64) or 64),
        )


def d4_transform_coord(r: int, c: int, size: int, sym: int) -> tuple[int, int]:
    last = size - 1
    s = sym & 7
    if s == 0:
        return r, c
    if s == 1:
        return c, last - r
    if s == 2:
        return last - r, last - c
    if s == 3:
        return last - c, r
    if s == 4:
        return r, last - c
    if s == 5:
        return c, r
    if s == 6:
        return last - r, c
    return last - c, last - r


def d4_canonical_key(board: list[int], size: int) -> tuple[int, ...]:
    n2 = size * size
    best: tuple[int, ...] | None = None
    for sym in range(8):
        transformed = [0] * n2
        for r in range(size):
            row_off = r * size
            for c in range(size):
                tr, tc = d4_transform_coord(r, c, size, sym)
                transformed[tr * size + tc] = int(board[row_off + c])
        key = tuple(transformed)
        if best is None or key < best:
            best = key
    return best if best is not None else tuple(0 for _ in range(n2))


def filter_d4_symmetry_moves(
    board: list[int], size: int, player_stone: int, candidates: list[int]
) -> list[int]:
    seen: set[tuple[int, ...]] = set()
    unique: list[int] = []
    buf = list(board)
    for mv in candidates:
        if mv < 0 or mv >= size * size or buf[mv] != 0:
            continue
        buf[mv] = player_stone
        key = d4_canonical_key(buf, size)
        buf[mv] = 0
        if key not in seen:
            seen.add(key)
            unique.append(mv)
    return unique


def estimate_board_balance(
    board: list[int], size: int, win_len: int, side_to_move: int
) -> float:
    """Fast deterministic threat/initiative evaluation in [-1, 1] (Black perspective)."""

    def cell(r: int, c: int) -> int:
        if 0 <= r < size and 0 <= c < size:
            return int(board[r * size + c])
        return 2

    score_b = 0.0
    score_w = 0.0
    b_o4 = w_o4 = b_c4 = w_c4 = b_o3 = w_o3 = 0
    center = (size - 1) * 0.5
    denom = max(center, 1.0)

    for r in range(size):
        for c in range(size):
            v = int(board[r * size + c])
            if v == 0:
                continue
            dist = max(abs(r - center), abs(c - center)) / denom
            pos_bonus = 0.25 * max(0.0, 1.0 - dist)
            if v == 1:
                score_b += pos_bonus
            else:
                score_w += pos_bonus

            for dr, dc in _DIRS:
                if cell(r - dr, c - dc) == v:
                    continue
                length = 1
                nr, nc = r + dr, c + dc
                while cell(nr, nc) == v:
                    length += 1
                    nr += dr
                    nc += dc
                if length >= win_len:
                    return 1.0 if v == 1 else -1.0
                open_ends = int(cell(r - dr, c - dc) == 0) + int(cell(nr, nc) == 0)
                if open_ends == 0:
                    continue
                w = 0.0
                if length == win_len - 1:
                    if open_ends == 2:
                        w = 40.0
                        if v == 1:
                            b_o4 += 1
                        else:
                            w_o4 += 1
                    else:
                        w = 10.0
                        if v == 1:
                            b_c4 += 1
                        else:
                            w_c4 += 1
                elif length == win_len - 2:
                    if open_ends == 2:
                        span = length
                        sr, sc = r - dr, c - dc
                        while cell(sr, sc) in (0, v) and span < win_len + 2:
                            span += 1
                            sr -= dr
                            sc -= dc
                        er, ec = nr, nc
                        while cell(er, ec) in (0, v) and span < win_len + 2:
                            span += 1
                            er += dr
                            ec += dc
                        if span >= win_len:
                            w = 7.0
                            if v == 1:
                                b_o3 += 1
                            else:
                                w_o3 += 1
                    else:
                        w = 1.8
                elif length == 2:
                    w = 1.4 if open_ends == 2 else 0.4
                elif length == 1:
                    w = 0.15 if open_ends == 2 else 0.05
                if v == 1:
                    score_b += w
                else:
                    score_w += w

    if side_to_move == 1:
        if b_o4 > 0 or b_c4 > 0:
            return 0.98
        if w_o4 > 0 or w_c4 >= 2:
            return -0.95
        if b_o3 > 0 and w_c4 == 0:
            score_b += 6.0
    else:
        if w_o4 > 0 or w_c4 > 0:
            return -0.98
        if b_o4 > 0 or b_c4 >= 2:
            return 0.95
        if w_o3 > 0 and b_c4 == 0:
            score_w += 6.0

    tempo = 1.6 if side_to_move == 1 else -1.6
    return float(math.tanh((score_b - score_w + tempo) / 10.0))


def _make_adapter(game_name: str) -> tuple[GomokuGameAdapter, int, int]:
    if game_name == "gomoku7":
        return GomokuGameAdapter(board_size=7, win_len=4, variant="gomoku7"), 7, 4
    variant = "gomoku15_free" if game_name == "gomoku15_free_fair" else game_name
    return GomokuGameAdapter(board_size=15, win_len=5, variant=variant), 15, 5


def generate_fair_opening(
    game_name: str,
    config: FairOpeningConfig | None = None,
    *,
    seed: int = 42,
    avoid_keys: set[tuple[int, ...]] | None = None,
    evaluator=None,
) -> dict:
    """Generate one deterministic balanced fair opening for a non-Renju Gomoku mode."""
    validate_fair_opening_option(game_name, True)
    cfg = config or FairOpeningConfig.for_game(game_name)
    base_adapter, size, win_len = _make_adapter(game_name)
    rng = random.Random(int(seed) ^ 0x51A793E1)
    min_plies = max(1, min(cfg.min_plies, 12 if size == 15 else 5))
    max_plies = max(min_plies, min(cfg.max_plies, 12 if size == 15 else 5))
    margin = min(cfg.edge_margin, max(0, (size - 2) // 2))
    max_span = max(2, size - 2 * margin)
    box_lo = max(2, min(cfg.box_min, max_span))
    box_hi = max(box_lo, min(cfg.box_max, max_span))

    best_fallback = None
    for _ in range(max(4, cfg.max_retries)):
        if cfg.style in ("pro", "long_pro") and size == 15:
            target_plies = max(min_plies, min(3, max_plies))
        else:
            target_plies = rng.randint(min_plies, max_plies)

        bh = rng.randint(box_lo, box_hi)
        bw = rng.randint(box_lo, box_hi)
        r0 = rng.randint(margin, size - margin - bh)
        c0 = rng.randint(margin, size - margin - bw)
        r1 = r0 + bh - 1
        c1 = c0 + bw - 1

        state = base_adapter.clone()
        moves: list[int] = []
        prefix_ok = True
        for ply in range(max(0, target_plies - 1)):
            legal = state.legal_moves()
            if cfg.style in ("pro", "long_pro") and size == 15 and ply == 0:
                pool = [7 * 15 + 7]
            elif cfg.style == "pro" and size == 15 and ply == 1:
                pool = [
                    m for m in legal if abs(m // 15 - 7) <= 1 and abs(m % 15 - 7) <= 1
                ]
            elif cfg.style == "long_pro" and size == 15 and ply == 1:
                pool = [
                    m for m in legal if abs(m // 15 - 7) <= 2 and abs(m % 15 - 7) <= 2
                ]
            else:
                pool = [
                    m
                    for m in legal
                    if r0 <= (m // size) <= r1 and c0 <= (m % size) <= c1
                ]
            if not pool:
                prefix_ok = False
                break
            chosen = None
            for _ in range(16):
                cand = rng.choice(pool)
                nxt = state.clone()
                nxt.apply_move(cand)
                if nxt.is_terminal():
                    continue
                val = estimate_board_balance(nxt._board, size, win_len, nxt._player)
                if abs(val) < 0.85:
                    chosen = (cand, nxt)
                    break
            if chosen is None:
                prefix_ok = False
                break
            moves.append(chosen[0])
            state = chosen[1]

        if not prefix_ok:
            continue

        legal = state.legal_moves()
        if cfg.style == "pro" and size == 15 and len(moves) == 2:
            raw_cands = [
                m for m in legal if 3 <= max(abs(m // 15 - 7), abs(m % 15 - 7)) <= 5
            ]
        elif cfg.style == "long_pro" and size == 15 and len(moves) == 2:
            raw_cands = [
                m for m in legal if 4 <= max(abs(m // 15 - 7), abs(m % 15 - 7)) <= 6
            ]
        else:
            er0, er1 = max(0, r0 - 1), min(size - 1, r1 + 1)
            ec0, ec1 = max(0, c0 - 1), min(size - 1, c1 + 1)
            raw_cands = [
                m
                for m in legal
                if er0 <= (m // size) <= er1 and ec0 <= (m % size) <= ec1
            ]
        if not raw_cands:
            continue

        unique_cands = filter_d4_symmetry_moves(
            state._board, size, state._player, raw_cands
        )
        hits = []
        attempt_best = None
        for mv in unique_cands:
            nxt = state.clone()
            nxt.apply_move(mv)
            if nxt.is_terminal():
                continue
            key = d4_canonical_key(nxt._board, size)
            if avoid_keys is not None and key in avoid_keys:
                continue
            if callable(evaluator):
                val = float(evaluator(nxt))
            else:
                val = estimate_board_balance(nxt._board, size, win_len, nxt._player)
            if abs(val) <= cfg.balance_window:
                hits.append((mv, val, key))
            elif attempt_best is None or abs(val) < abs(attempt_best[1]):
                attempt_best = (mv, val, key)

        if hits:
            mv, val, key = rng.choice(hits)
            return {
                "moves": moves + [mv],
                "balance_value": round(float(val), 6),
                "canonical_key": key,
                "style": cfg.style,
                "game": game_name,
            }
        if attempt_best is not None:
            mv, val, key = attempt_best
            if best_fallback is None or abs(val) < abs(best_fallback["balance_value"]):
                best_fallback = {
                    "moves": moves + [mv],
                    "balance_value": round(float(val), 6),
                    "canonical_key": key,
                    "style": cfg.style,
                    "game": game_name,
                }

    if best_fallback is None:
        raise RuntimeError(f"failed to generate fair opening for {game_name}")
    return best_fallback


def generate_fair_opening_book(
    game_name: str,
    count: int = 32,
    *,
    config: FairOpeningConfig | None = None,
    seed: int = 42,
    evaluator=None,
) -> list[list[int]]:
    """Generate `count` D4-deduplicated balanced openings for a non-Renju Gomoku mode."""
    validate_fair_opening_option(game_name, True)
    cfg = config or FairOpeningConfig.for_game(game_name)
    avoid: set[tuple[int, ...]] = set()
    book: list[list[int]] = []
    for idx in range(max(1, int(count))):
        item_seed = (int(seed) + idx * 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF
        entry = generate_fair_opening(
            game_name,
            cfg,
            seed=item_seed,
            avoid_keys=avoid,
            evaluator=evaluator,
        )
        avoid.add(entry["canonical_key"])
        book.append(list(entry["moves"]))
    return book


def load_or_generate_opening_book(
    game_name: str,
    cfg: dict | None = None,
    *,
    count: int = 32,
    seed: int = 42,
) -> list[list[int]]:
    """Load an opening book JSON/text file if configured, else generate a fair book."""
    cfg = cfg or {}
    enabled = bool(cfg.get("fair_opening", game_name in FAIR_OPENING_DEFAULT_ON_GAMES))
    validate_fair_opening_option(game_name, enabled)
    if not enabled:
        return []
    book_path = cfg.get("fair_opening_book")
    if book_path:
        path = Path(str(book_path))
        text = path.read_text(encoding="utf-8").strip()
        if text.startswith("[") or text.startswith("{"):
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                parsed = parsed.get("openings") or parsed.get("book") or []
            return [[int(m) for m in seq] for seq in parsed if isinstance(seq, list)]
        lines = []
        size = 7 if game_name == "gomoku7" else 15
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            seq = []
            for tok in line.replace(";", " ").split():
                if "," in tok:
                    r_s, c_s = tok.split(",", 1)
                    seq.append(int(r_s) * size + int(c_s))
                else:
                    seq.append(int(tok))
            if seq:
                lines.append(seq)
        if lines:
            return lines
    book_size = max(int(count), int(cfg.get("fair_opening_book_size", 0) or 0))
    return generate_fair_opening_book(
        game_name,
        count=book_size,
        config=FairOpeningConfig.for_game(game_name, cfg),
        seed=seed,
    )
