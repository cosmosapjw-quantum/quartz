"""Stockfish-anchored Elo 1000 evaluator for paired two-seat chess matches.

Stockfish 19 (full-strength ~3650 CCRL Elo, SFNNv16 QAT nn-1a298aa575a0.nnue)
and legacy Stockfish 16 (~3540 CCRL Elo) restrict UCI_Elo to [1320, 3190].
Under the fixed-slope 400 * log10 logistic Bradley-Terry / Elo law anchored at
effective CCRL Elo R_eff (equal to UCI_Elo on Stockfish 16, or empirically
calibrated via `SF19_CALIBRATION.json` on Stockfish 19 where PawnValue changed
from 126 to 208 without rescaling Skill::pick_best's /128 noise divisor), a
target rating R_target (default 1000) maps to the exact expected score rate:

    p*(R_target | R_eff) = 1 / (1 + 10^((R_eff - R_target) / 400))

At Stockfish 16 (R_target=1000, R_eff=1320), p* = 1 / (1 + 10^0.8) ~= 0.136807.
At calibrated Stockfish 19 UCI_Elo=1320, R_eff is pinned inside the sealed spec
as `effective_anchor_elo`, preserving the true 1000-Elo bar across versions.

Each statistical unit is an unseen 8-ply legal opening played on both seats
(candidate White, candidate Black) against the pinned Stockfish binary. Pair
scores X_i in {0, 1/4, 1/2, 3/4, 1} feed Quartz's exact anytime-valid bounded
mixture e-process across consecutive registered attempts.

This measures strength strictly against the pinned Stockfish CCRL/UCI_Elo scale,
never human Lichess/FIDE Elo (`human_elo` is always None).
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re

from . import panel_elo as pe
from .target_pool import check


SCHEMA = "quartz-chess-stockfish-v1"
SCALE = "stockfish-uci-elo-logistic-v1"
TARGET_POOL = "stockfish/uci_elo"
RULES = "fide-standard-8ply-v1"
UCI_ELO_MIN = 1320
UCI_ELO_MAX = 3190
UCI_REQUIRED_THREADS = 1
UCI_REQUIRED_HASH = 16
MIN_CUTOFF_PAIRS = 64
STOCKFISH_19_SHA256 = "0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19"
STOCKFISH_19_VERSION = "Stockfish-19"
STOCKFISH_19_CCRL_FULL_ELO = 3650
STOCKFISH_16_LEGACY_SHA256 = "00628bd9c9855c1b7ff93d7f8d51b413586cdc6336fe637f9a14a61531a05aca"
STOCKFISH_16_CCRL_FULL_ELO = 3540

_TAG = re.compile(r'\[([A-Za-z]+) "([^"\n]*)"\]')
_EMT_RE = re.compile(r"\{\[%emt\s+(\d+):([0-5]\d):([0-5]\d)\.(\d{3})\]\}")
_SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
_SPEC_KEYS = {
    "game",
    "pool",
    "target",
    "anchor_uci_elo",
    "stockfish_sha256",
    "uci_options",
    "rules",
    "clock",
    "sampling",
}
_OPTIONAL_SPEC_KEYS = {
    "effective_anchor_elo",
    "stockfish_version",
    "stockfish_full_elo",
}
_UCI_OPT_KEYS = {"Threads", "Hash", "UCI_LimitStrength", "UCI_Elo"}
_PGN_TAGS = {
    "Event",
    "Site",
    "Date",
    "Round",
    "White",
    "Black",
    "Result",
    "TimeControl",
    "Termination",
}


def target_score(target: int = 1000, anchor_uci_elo: int = UCI_ELO_MIN) -> float:
    """Expected score rate for `target` Elo vs Stockfish `anchor_uci_elo`."""
    check(
        type(target) is int and 0 <= target <= 4000,
        "target must be an integer in [0, 4000]",
    )
    check(
        type(anchor_uci_elo) is int and UCI_ELO_MIN <= anchor_uci_elo <= UCI_ELO_MAX,
        f"anchor_uci_elo must be an integer in [{UCI_ELO_MIN}, {UCI_ELO_MAX}]",
    )
    return 1.0 / (1.0 + 10.0 ** ((anchor_uci_elo - target) / 400.0))


def sf_elo_from_score(p: float, anchor_uci_elo: int = UCI_ELO_MIN) -> float | None:
    """Logistic Elo coordinate anchored at `anchor_uci_elo`, or None at 0/1."""
    check(
        type(anchor_uci_elo) is int and UCI_ELO_MIN <= anchor_uci_elo <= UCI_ELO_MAX,
        f"anchor_uci_elo must be an integer in [{UCI_ELO_MIN}, {UCI_ELO_MAX}]",
    )
    check(type(p) in (int, float) and math.isfinite(p) and 0.0 <= p <= 1.0, "score range")
    if p <= 0.0 or p >= 1.0:
        return None
    return anchor_uci_elo + 400.0 * (math.log10(p) - math.log10(1.0 - p))


def calibrated_target_score(
    target: int = 1000, effective_anchor_elo: float = float(UCI_ELO_MIN)
) -> float:
    """Expected score rate for `target` Elo vs calibrated `effective_anchor_elo`."""
    check(
        type(target) is int and 0 <= target <= 4000,
        "target must be an integer in [0, 4000]",
    )
    check(
        type(effective_anchor_elo) in (int, float)
        and not isinstance(effective_anchor_elo, bool)
        and math.isfinite(effective_anchor_elo)
        and 500.0 <= float(effective_anchor_elo) <= 4000.0,
        "effective_anchor_elo must be finite in [500.0, 4000.0]",
    )
    return 1.0 / (1.0 + 10.0 ** ((float(effective_anchor_elo) - target) / 400.0))


def calibrated_sf_elo_from_score(
    p: float, effective_anchor_elo: float = float(UCI_ELO_MIN)
) -> float | None:
    """Logistic Elo coordinate anchored at calibrated `effective_anchor_elo`, or None at 0/1."""
    check(
        type(effective_anchor_elo) in (int, float)
        and not isinstance(effective_anchor_elo, bool)
        and math.isfinite(effective_anchor_elo)
        and 500.0 <= float(effective_anchor_elo) <= 4000.0,
        "effective_anchor_elo must be finite in [500.0, 4000.0]",
    )
    check(type(p) in (int, float) and math.isfinite(p) and 0.0 <= p <= 1.0, "score range")
    if p <= 0.0 or p >= 1.0:
        return None
    return float(effective_anchor_elo) + 400.0 * (math.log10(p) - math.log10(1.0 - p))


def power_summary(
    pairs: int,
    attempt: int = 1,
    target: int = 1000,
    anchor_uci_elo: int = UCI_ELO_MIN,
    *,
    effective_anchor_elo: float | None = None,
) -> dict:
    """Compute exact minimum passing score & Elo power metrics for `pairs` two-seat pairs."""
    check(type(pairs) is int and pairs > 0, "pairs must be positive int")
    check(type(attempt) is int and attempt >= 1, "attempt must be >= 1")
    eff = float(anchor_uci_elo) if effective_anchor_elo is None else float(effective_anchor_elo)
    p_star = (
        calibrated_target_score(target, eff)
        if effective_anchor_elo is not None
        else target_score(target, anchor_uci_elo)
    )
    risk = pe.RISK / (attempt * (attempt + 1))
    barrier = math.log(2.0 / risk)
    min_quarter_sum = None
    for total_q in range(0, 4 * pairs + 1):
        # Tightest variance distribution for given sum (concentrated near mean) gives
        # the earliest crossing threshold:
        lo_val = total_q // pairs
        hi_cnt = total_q - lo_val * pairs
        tight = [0, 0, 0, 0, 0]
        tight[lo_val] = pairs - hi_cnt
        if hi_cnt > 0:
            tight[lo_val + 1] = hi_cnt
        if pe._lower(tight, barrier) > p_star:
            min_quarter_sum = total_q
            break
    min_score = (min_quarter_sum / (4.0 * pairs)) if min_quarter_sum is not None else None
    max_zero_hi = 1.0 - pe._lower([pairs, 0, 0, 0, 0][::-1], barrier)
    min_passing_elo = None
    if min_score is not None and 0.0 < min_score < 1.0:
        min_passing_elo = (
            calibrated_sf_elo_from_score(min_score, eff)
            if effective_anchor_elo is not None
            else sf_elo_from_score(min_score, anchor_uci_elo)
        )
    out = dict(
        pairs=pairs,
        games=2 * pairs,
        attempt=attempt,
        risk=risk,
        target_score=p_star,
        min_passing_score_tight=min_score,
        min_passing_sf_elo=min_passing_elo,
        can_certify_below_on_sweep_loss=bool(max_zero_hi < p_star),
        all_loss_upper=max_zero_hi,
        min_cutoff_pairs=MIN_CUTOFF_PAIRS,
        sufficient_cutoff_power=(pairs >= MIN_CUTOFF_PAIRS),
    )
    if effective_anchor_elo is not None:
        out["effective_anchor_elo"] = eff
    return out


class DilutedStockfishOpponent:
    """Deterministic fixed-seed epsilon-random diluted Stockfish UCI_Elo=1320 rung.

    Bridges the [240..1320] Elo ladder gap without modifying Stockfish binaries
    or distilling Stockfish evaluations into any neural network.
    """

    def __init__(self, sf_engine, *, eps: float, seed: int = 20270102, move_time_s: float = 0.008):
        check(0.0 <= eps <= 1.0, "eps must be in [0, 1]")
        self.sf_engine = sf_engine
        self.eps = float(eps)
        self.seed = int(seed)
        self.move_time_s = float(move_time_s)

    def play(self, board, *, opening_hash: str, seat: int, game_id=None) -> str:
        import chess.engine

        legal = sorted(m.uci() for m in board.legal_moves)
        check(bool(legal), "no legal moves for diluted stockfish")
        h = hashlib.sha256(
            f"{self.seed}:{opening_hash}:{seat}:{board.ply()}".encode()
        ).digest()
        u_draw = int.from_bytes(h[:8], "big") / float(1 << 64)
        if u_draw < self.eps:
            idx = int.from_bytes(h[8:16], "big") % len(legal)
            return legal[idx]
        mv = self.sf_engine.play(
            board,
            chess.engine.Limit(time=self.move_time_s),
            game=game_id,
        ).move
        return mv.uci()


def format_emt_comment(elapsed_ns: int) -> str:
    """Format non-negative nanoseconds as canonical PGN `{[%emt H:MM:SS.mmm]}`."""
    check(type(elapsed_ns) is int and elapsed_ns >= 0, "emt ns must be non-negative int")
    total_ms = elapsed_ns // 1_000_000
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, ms = divmod(rem, 1_000)
    return f"{{[%emt {hours}:{minutes:02d}:{seconds:02d}.{ms:03d}]}}"


def _parse_emt_ms(token: str) -> int | None:
    m = _EMT_RE.fullmatch(token)
    if m is None:
        return None
    h, mn, sc, ms = (int(g) for g in m.groups())
    return ((h * 60 + mn) * 60 + sc) * 1000 + ms


def opening_id(moves: list[str]) -> str:
    """Match tools.v13.dev_replay.fingerprint and quartz.chess_rapid.opening_id."""
    return hashlib.sha256(
        json.dumps(moves, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def opponent_id(spec: dict) -> str:
    """Canonical Stockfish opponent identifier derived from the pinned spec."""
    return f"stockfish:{spec['stockfish_sha256'][:16]}:elo{spec['anchor_uci_elo']}"


def _validate_spec(spec) -> dict:
    check(
        type(spec) is dict
        and _SPEC_KEYS <= set(spec) <= (_SPEC_KEYS | _OPTIONAL_SPEC_KEYS),
        "invalid stockfish spec",
    )
    check(spec["game"] == "chess", "wrong game")
    check(spec["pool"] == TARGET_POOL, "wrong stockfish pool")
    check(spec["rules"] == RULES, "wrong rules")
    pe._sha(spec["stockfish_sha256"])
    pe._id(spec["clock"])
    pe._id(spec["sampling"])
    target_score(spec["target"], spec["anchor_uci_elo"])
    if "effective_anchor_elo" in spec:
        eff = spec["effective_anchor_elo"]
        check(
            type(eff) in (int, float)
            and not isinstance(eff, bool)
            and math.isfinite(eff)
            and 500.0 <= float(eff) <= 4000.0,
            "invalid effective_anchor_elo",
        )
    if "stockfish_version" in spec:
        pe._id(spec["stockfish_version"])
    if "stockfish_full_elo" in spec:
        full = spec["stockfish_full_elo"]
        check(
            type(full) in (int, float)
            and not isinstance(full, bool)
            and math.isfinite(full)
            and 2000.0 <= float(full) <= 4500.0,
            "invalid stockfish_full_elo",
        )
    opts = spec["uci_options"]
    check(type(opts) is dict and set(opts) == _UCI_OPT_KEYS, "invalid uci_options")
    check(
        type(opts["Threads"]) is int and opts["Threads"] == UCI_REQUIRED_THREADS,
        "Threads must be integer 1",
    )
    check(
        type(opts["Hash"]) is int and opts["Hash"] == UCI_REQUIRED_HASH,
        "Hash must be integer 16",
    )
    check(opts["UCI_LimitStrength"] is True, "UCI_LimitStrength must be true")
    check(
        type(opts["UCI_Elo"]) is int and opts["UCI_Elo"] == spec["anchor_uci_elo"],
        "UCI_Elo must equal anchor_uci_elo",
    )
    return spec


def _date(s: str) -> date:
    check(
        type(s) is str and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s),
        "expected ISO calendar date",
    )
    return date.fromisoformat(s)


def _unit(unit) -> dict:
    from .dead import Board

    check(
        type(unit) is dict and set(unit) == {"unit_id", "moves"},
        "invalid roster unit",
    )
    uid = pe._id(unit["unit_id"])
    moves = unit["moves"]
    check(type(moves) is list and len(moves) == 8, "expected eight-ply opening")
    board = Board()
    for token in moves:
        check(
            type(token) is str
            and not board.is_game_over(claim_draw=False)
            and token in {m.uci() for m in board.legal_moves},
            "illegal opening",
        )
        board.push_uci(token)
    check(not board.is_game_over(claim_draw=False), "terminal opening")
    return dict(unit_id=uid, opening=opening_id(moves))


def _game(pgn, seat, candidate, unit, spec, k):
    """Validate one canonical LF SAN PGN against the pinned Stockfish spec."""
    from .dead import Board

    check(type(pgn) is str and "\r" not in pgn, "expected PGN string with LF")
    parts = pgn.strip().split("\n\n", 1)
    check(len(parts) == 2, "expected PGN header and movetext")
    header, body = parts
    entries = []
    for line in header.splitlines():
        m = _TAG.fullmatch(line)
        check(m is not None, "invalid PGN tag")
        entries.append(m.groups())
    tags = pe._strict(entries)
    check(set(tags) == _PGN_TAGS, "unexpected PGN tag set")
    day = _date(tags["Date"].replace(".", "-"))
    check(tags["Date"] == day.isoformat().replace("-", "."), "invalid Date format")
    opp = opponent_id(spec)
    players = (candidate, opp)
    check(
        (tags["White"], tags["Black"]) == players[::seat]
        and tags["Event"] == "Quartz stockfish"
        and tags["Site"] == "Local"
        and tags["TimeControl"] == spec["clock"]
        and tags["Round"] == str(k),
        "wrong game metadata or seat",
    )
    result = tags["Result"]
    term = tags["Termination"]
    check(result in _SCORE and term in ("normal", "claim draw"), "unfinished game")
    check("(" not in body and ")" not in body, "unexpected PGN variation")
    has_comment = "{" in body or "}" in body
    # Tokenize keeping `{[%emt ...]}` comments intact as single tokens.
    tokens = []
    pos = 0
    while pos < len(body):
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if pos >= len(body):
            break
        if body[pos] == "{":
            end_brace = body.find("}", pos)
            check(end_brace != -1, "unterminated PGN comment")
            tok = body[pos : end_brace + 1]
            check(_parse_emt_ms(tok) is not None, "unexpected PGN comment")
            tokens.append(tok)
            pos = end_brace + 1
        else:
            start = pos
            while pos < len(body) and not body[pos].isspace() and body[pos] not in "{}":
                pos += 1
            check(pos > start, "invalid PGN token")
            tokens.append(body[start:pos])
    check(tokens and tokens.pop() == result, "missing or mismatched result")
    board = Board()
    i = 0
    cand_emt_ms = []
    post_open_moves = 0
    while i < len(tokens):
        check(not board.is_game_over(claim_draw=False), "continued after terminal")
        if board.turn:
            check(tokens[i] == f"{board.fullmove_number}.", "move number")
            i += 1
        check(i < len(tokens), "missing move")
        move = board.parse_san(tokens[i])
        check(
            move in board.legal_moves and board.san(move) == tokens[i],
            "not canonical SAN",
        )
        mover_is_white = board.turn
        ply_now = board.ply()
        i += 1
        emt_ms = None
        if i < len(tokens) and tokens[i].startswith("{"):
            emt_ms = _parse_emt_ms(tokens[i])
            check(emt_ms is not None and emt_ms >= 0, "invalid emt comment")
            i += 1
        if ply_now < 8:
            check(move.uci() == unit["moves"][ply_now], "opening mismatch")
        else:
            post_open_moves += 1
            if has_comment:
                check(emt_ms is not None, "missing emt comment on post-opening move")
                if (seat == 1 and mover_is_white) or (seat == -1 and not mover_is_white):
                    cand_emt_ms.append(emt_ms)
        board.push(move)
    check(board.ply() >= 8, "truncated opening")
    end = board.outcome(claim_draw=False)
    if term == "normal":
        check(end is not None and end.result() == result, "terminal result mismatch")
    else:
        check(
            end is None and result == "1/2-1/2" and board.can_claim_draw(),
            "invalid claim draw",
        )
    raw_score = _SCORE[result]
    out = dict(
        seat=seat,
        opponent=opp,
        unit_id=unit["unit_id"],
        opening=opening_id(unit["moves"]),
        score=raw_score if seat == 1 else 1.0 - raw_score,
        record=hashlib.sha256(pgn.encode()).hexdigest(),
        candidate=candidate,
        spec=pe._digest(spec),
    )
    if has_comment:
        out["emt_checked"] = bool(post_open_moves > 0)
        out["max_candidate_emt_ms"] = max(cand_emt_ms) if cand_emt_ms else None
    return out


def _replay(campaign):
    check(
        type(campaign) is dict and set(campaign) == {"spec", "exclusions", "attempts"},
        "invalid campaign schema",
    )
    spec = _validate_spec(campaign["spec"])
    exclusions = campaign["exclusions"]
    check(
        type(exclusions) is list
        and len({pe._sha(i) for i in exclusions}) == len(exclusions),
        "invalid exclusions",
    )
    attempts = campaign["attempts"]
    check(type(attempts) is list and len(attempts) > 0, "empty campaign")
    seen_openings = set(exclusions)
    seen_units = set()
    seen_records = set()
    seals = []
    reports = []
    previous = prior = None
    first_crossing = None
    anchor_elo = spec["anchor_uci_elo"]
    has_eff = "effective_anchor_elo" in spec
    eff_anchor = float(spec["effective_anchor_elo"]) if has_eff else float(anchor_elo)
    p_star = (
        calibrated_target_score(spec["target"], eff_anchor)
        if has_eff
        else target_score(spec["target"], anchor_elo)
    )

    for k, run in enumerate(attempts, 1):
        check(
            type(run) is dict
            and set(run) == {"candidate", "roster", "results"}
            and type(run["roster"]) is list
            and len(run["roster"]) > 0,
            "invalid attempt",
        )
        candidate = pe._sha(run["candidate"])
        check(candidate != spec["stockfish_sha256"], "self comparison")
        norm_roster = [_unit(u) for u in run["roster"]]
        reg = pe._digest([SCHEMA, spec, norm_roster, candidate, k, previous])
        bound = pe._digest([SCHEMA, reg, exclusions, prior])
        for u in norm_roster:
            check(u["unit_id"] not in seen_units, "reused unit_id")
            check(u["opening"] not in seen_openings, "exposed or reused opening")
            seen_units.add(u["unit_id"])
            seen_openings.add(u["opening"])
        games = run["results"]
        pairs = None
        if games is not None:
            check(
                type(games) is list and len(games) == len(run["roster"]),
                "missing pair results",
            )
            pairs = []
            hist = [0] * 5
            wins = draws = losses = 0
            for u, pair in zip(run["roster"], games, strict=True):
                check(type(pair) is list and len(pair) == 2, "expected two-seat pair")
                parsed_pair = []
                quarter = 0
                for s, seat in zip(pair, (1, -1), strict=True):
                    g = _game(s, seat, candidate, u, spec, k)
                    check(g["record"] not in seen_records, "duplicate PGN record")
                    seen_records.add(g["record"])
                    parsed_pair.append(g)
                    sc = g["score"]
                    quarter += int(round(2 * sc))
                    if sc == 1.0:
                        wins += 1
                    elif sc == 0.5:
                        draws += 1
                    else:
                        losses += 1
                hist[quarter] += 1
                pairs.append(parsed_pair)
            n_pairs = sum(hist)
            risk = pe.RISK / (k * (k + 1))
            barrier = math.log(2.0 / risk)
            lo = pe._lower(hist, barrier)
            hi = 1.0 - pe._lower(hist[::-1], barrier)
            score = sum(idx * cnt for idx, cnt in enumerate(hist)) / (4.0 * n_pairs)
            passed = lo > p_star
            if passed and first_crossing is None:
                first_crossing = dict(attempt=k, candidate=candidate)
            rep_entry = dict(
                attempt=k,
                candidate=candidate,
                pairs=n_pairs,
                games=2 * n_pairs,
                wins=wins,
                draws=draws,
                losses=losses,
                histogram=hist,
                score=score,
                lower=lo,
                upper=hi,
                risk=risk,
                target_score=p_star,
                anchor_uci_elo=anchor_elo,
                sf_elo=(
                    calibrated_sf_elo_from_score(score, eff_anchor)
                    if has_eff
                    else sf_elo_from_score(score, anchor_elo)
                ),
                sf_elo_interval=[
                    (
                        calibrated_sf_elo_from_score(lo, eff_anchor)
                        if has_eff
                        else sf_elo_from_score(lo, anchor_elo)
                    ),
                    (
                        calibrated_sf_elo_from_score(hi, eff_anchor)
                        if has_eff
                        else sf_elo_from_score(hi, anchor_elo)
                    ),
                ],
                elo_boundary=(
                    "negative" if score == 0.0 else "positive" if score == 1.0 else None
                ),
                above_target=passed,
                below_target=hi < p_star,
                sf_1000=(spec["target"] == 1000 and passed),
                min_cutoff_pairs=MIN_CUTOFF_PAIRS,
                sufficient_cutoff_power=(n_pairs >= MIN_CUTOFF_PAIRS),
                power=power_summary(
                    n_pairs,
                    k,
                    spec["target"],
                    anchor_elo,
                    effective_anchor_elo=(eff_anchor if has_eff else None),
                ),
                void=False,
            )
            if has_eff:
                rep_entry["effective_anchor_elo"] = eff_anchor
                rep_entry["nominal_target_score"] = target_score(spec["target"], anchor_elo)
                rep_entry["nominal_sf_elo_interval"] = [
                    sf_elo_from_score(lo, anchor_elo),
                    sf_elo_from_score(hi, anchor_elo),
                ]
            reports.append(rep_entry)
        else:
            reports.append(
                dict(
                    attempt=k,
                    candidate=candidate,
                    above_target=False,
                    below_target=False,
                    sf_1000=False,
                    void=True,
                )
            )
        previous = pe._digest([reg, pairs])
        prior = pe._digest([SCHEMA, bound, previous])
        seals.append(dict(registration=bound, receipt=prior))

    return seals, dict(
        schema=SCHEMA,
        scale=SCALE,
        spec=spec,
        reports=reports,
        first_crossing=first_crossing,
        receipt=prior,
    )


def stamps(campaign: dict) -> list[dict]:
    """Compute pre-play registration and post-play receipt seals."""
    return _replay(campaign)[0]


def audit(
    campaign: dict,
    witness: list[dict],
    *,
    candidate: str,
    spec: str,
    receipt: str,
    excluded=(),
    require_cutoff_power: bool = False,
) -> dict:
    """Verify seals, pins, exposure exclusions, and return audited Stockfish Elo."""
    seals, report = _replay(campaign)
    check(
        type(witness) is list
        and seals == witness
        and seals[-1]["receipt"] == pe._sha(receipt),
        "unwitnessed history",
    )
    check(pe._digest(report["spec"]) == pe._sha(spec), "spec mismatch")
    check(
        campaign["attempts"][-1]["candidate"] == pe._sha(candidate),
        "wrong latest candidate",
    )
    check(
        isinstance(excluded, (list, tuple, set))
        and {pe._sha(x) for x in excluded} <= set(campaign["exclusions"]),
        "missing exposure",
    )
    latest = report["reports"][-1]
    check(not latest["void"], "latest attempt void")
    if require_cutoff_power:
        check(
            latest["pairs"] >= MIN_CUTOFF_PAIRS,
            f"insufficient cutoff power: {latest['pairs']} < {MIN_CUTOFF_PAIRS} pairs",
        )
    return dict(
        schema=SCHEMA,
        scale=SCALE,
        spec=report["spec"],
        receipt=receipt,
        **latest,
        first_crossing=report["first_crossing"],
        human_elo=None,
        human_1000=False,
    )


def calibrate_ladder(*, matches: list[tuple[str, str, int, int, int]], anchors: list[dict]) -> dict:
    """Diagnostic multi-rung Stockfish-anchored BT-MLE fit (fixed slope a=1.0).

    Never overrides the exact anytime-valid `sf_1000` cutoff decision.
    """
    from .evaluation import AnchorEntry, AnchorManifest, RatingLadder, ScaleCalibrator

    check(isinstance(matches, list) and len(matches) > 0, "empty matches")
    check(isinstance(anchors, list) and len(anchors) > 0, "empty anchors")
    entries = []
    for row in anchors:
        check(
            type(row) is dict and {"id", "engine_hash", "target_elo"} <= set(row),
            "invalid anchor entry",
        )
        entries.append(
            AnchorEntry(
                id=str(row["id"]),
                engine_hash=str(row["engine_hash"]),
                target_elo=float(row["target_elo"]),
                weight=float(row.get("weight", 1.0)),
                description=str(row.get("description", "")),
            )
        )
    ladder = RatingLadder()
    ladder.update_from_period(matches)
    manifest = AnchorManifest(anchors=entries)
    cal = ScaleCalibrator(manifest)
    slope, offset = cal.calibrate(ladder)
    players = {}
    for name, rec in sorted(ladder.players.items()):
        players[name] = dict(
            internal_elo=rec.mu_elo,
            calibrated_sf_elo=cal.published_elo(rec.mu_elo),
            se=rec.rd_elo,
            games=rec.games_played,
            component_id=rec.component_id,
        )
    return dict(
        scale="stockfish-bt-ladder-diagnostic-v1",
        slope_a=slope,
        offset_b=offset,
        residuals=cal.residuals(ladder),
        players=players,
        diagnostics=ladder.diagnostics(),
        diagnostic_only=True,
        human_elo=None,
    )


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pe._strict)


def main(argv=None, *, custody: bool = False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    if not custody:
        parser.add_argument("witness", type=Path)
        for key in ("candidate", "spec", "receipt"):
            parser.add_argument("--" + key, required=True)
        parser.add_argument(
            "--excluded", type=Path, help="additional required exposure list"
        )
    args = parser.parse_args(argv)
    try:
        ledger = _read(args.campaign)
        if custody:
            result = dict(spec=pe._digest(ledger["spec"]), witness=stamps(ledger))
        else:
            result = audit(
                ledger,
                _read(args.witness),
                candidate=args.candidate,
                spec=args.spec,
                receipt=args.receipt,
                excluded=_read(args.excluded) if args.excluded else [],
            )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main(custody=True)
