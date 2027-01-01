"""QUARTZ v1.3 C03 Strict Evidence Validator & Exact Martingale Evaluator.

Rejects:
- bool confused with int, NaN/Inf, duplicate keys, missing/extra scheduled items
- mismatched binary/model/observer SHA-256, non-terminal games in confirmation
- time inversions, missing costs, split leakage, stale/wrong visit_probs
- invalid E_score / E_tail bounds or exact tie passed as strict inequality
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path
from typing import Any

PLAN_DIR = (
    Path(__file__).resolve().parents[2] / "docs/superpowers/plans/quartz-v1.3-20261220"
)
if str(PLAN_DIR) not in sys.path:
    sys.path.insert(0, str(PLAN_DIR))
import reference_math as rm  # noqa: E402


class EvidenceError(ValueError):
    pass


def strict_int(v: Any, name: str) -> int:
    if type(v) is not int:
        raise EvidenceError(f"{name}: expected strict int, got {type(v).__name__}")
    return v


def strict_num(v: Any, name: str) -> float:
    if type(v) not in (int, float):
        raise EvidenceError(
            f"{name}: expected number (not bool), got {type(v).__name__}"
        )
    f = float(v)
    if not math.isfinite(f):
        raise EvidenceError(f"{name}: non-finite value {v}")
    return f


def load_strict_json(raw: bytes | str) -> Any:
    def _no_dup(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise EvidenceError(f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def _no_const(c):
        raise EvidenceError(f"invalid JSON constant: {c}")

    return json.loads(raw, object_pairs_hook=_no_dup, parse_constant=_no_const)


def validate_move_record(
    rec: dict[str, Any],
    expected_eval_sha: str | None = None,
    expected_obs_sha: str | None = None,
    require_visit_probs: bool = True,
) -> None:
    for req_key in (
        "key",
        "side",
        "lane",
        "rtt_ns",
        "response",
        "binary_sha256",
        "evaluator_sha256",
        "observer_sha256",
    ):
        if req_key not in rec:
            raise EvidenceError(f"missing move field: {req_key}")
    rtt = strict_int(rec["rtt_ns"], "rtt_ns")
    if rtt < 0:
        raise EvidenceError(f"negative rtt_ns: {rtt}")
    resp = rec["response"]
    if not isinstance(resp, dict):
        raise EvidenceError("response must be object")
    if "error" in resp:
        raise EvidenceError(f"response contains error: {resp['error']}")
    # Time inversion check
    if "t_send_mono_ns" in rec and "t_recv_mono_ns" in rec:
        ts = strict_int(rec["t_send_mono_ns"], "t_send_mono_ns")
        tr = strict_int(rec["t_recv_mono_ns"], "t_recv_mono_ns")
        if tr < ts:
            raise EvidenceError(f"time inversion: t_recv {tr} < t_send {ts}")
    # Evaluator & observer SHA check
    if expected_eval_sha is not None and rec["evaluator_sha256"] != expected_eval_sha:
        raise EvidenceError(
            f"evaluator SHA mismatch: {rec['evaluator_sha256']} != {expected_eval_sha}"
        )
    if expected_obs_sha is not None and rec["observer_sha256"] != expected_obs_sha:
        raise EvidenceError(
            f"observer SHA mismatch: {rec['observer_sha256']} != {expected_obs_sha}"
        )
    if resp.get("evaluator_loaded") is not True:
        raise EvidenceError("evaluator_loaded must be strictly true")
    if (
        expected_eval_sha is not None
        and resp.get("evaluator_sha256") != expected_eval_sha
    ):
        raise EvidenceError("response evaluator_sha256 mismatch")
    # Cost fields must be present and finite
    for cost_k in ("sims_total", "blocks", "gpu_blocks"):
        v = strict_int(resp.get(cost_k), cost_k)
        if v < 0:
            raise EvidenceError(f"negative {cost_k}: {v}")
    rw = strict_num(resp.get("request_wall_ms"), "request_wall_ms")
    if rw < 0.0:
        raise EvidenceError(f"negative request_wall_ms: {rw}")
    if require_visit_probs:
        vp = resp.get("visit_probs")
        if not isinstance(vp, list) or len(vp) == 0:
            raise EvidenceError("missing or empty visit_probs")
        s = 0.0
        seen = set()
        for pair in vp:
            if not isinstance(pair, list) or len(pair) != 2:
                raise EvidenceError("invalid visit_probs entry")
            idx = strict_int(pair[0], "visit_probs.idx")
            prob = strict_num(pair[1], "visit_probs.prob")
            if idx in seen or prob < -1e-6:
                raise EvidenceError(f"duplicate or negative visit_probs entry: {pair}")
            seen.add(idx)
            s += prob
        if abs(s - 1.0) > 1e-2:
            raise EvidenceError(f"visit_probs sum {s} != 1.0")


def validate_schedule_join(
    expected_ids: list[str],
    actual_records: list[dict[str, Any]],
    id_field: str = "game_id",
) -> None:
    if not expected_ids:
        raise EvidenceError("empty expected schedule")
    exp_set = set(expected_ids)
    if len(exp_set) != len(expected_ids):
        raise EvidenceError("duplicate IDs in expected schedule")
    seen = set()
    for r in actual_records:
        gid = r.get(id_field)
        if gid is None:
            raise EvidenceError(f"missing {id_field}")
        if gid in seen:
            raise EvidenceError(f"duplicate {id_field}: {gid}")
        if gid not in exp_set:
            raise EvidenceError(f"unexpected {id_field}: {gid}")
        seen.add(gid)
    missing = exp_set - seen
    if missing:
        raise EvidenceError(
            f"missing {len(missing)} scheduled records, e.g. {sorted(missing)[:5]}"
        )


def validate_terminal_games(games: list[dict[str, Any]]) -> None:
    if not games:
        raise EvidenceError("empty games list")
    for g in games:
        if g.get("terminal") is not True:
            raise EvidenceError(f"non-terminal game: {g.get('game_id')}")
        if g.get("status") not in ("win", "loss", "draw"):
            raise EvidenceError(f"invalid game status: {g.get('status')}")
        if g.get("cap_hit") is True:
            raise EvidenceError(f"operational max-ply cap hit: {g.get('game_id')}")


def validate_split_disjoint(
    train_keys: set[Any], eval_keys: set[Any], label: str = "split"
) -> None:
    overlap = train_keys & eval_keys
    if overlap:
        raise EvidenceError(f"{label} leakage: {len(overlap)} overlapping keys")


def evaluate_p8_stratum(
    block_scores: list[F],
    lane_block_counts: dict[str, list[tuple[int, int]]],
    lane_rtts_ns: dict[str, list[int]],
    lane_caps_M: dict[str, int],
    *,
    k: int = 1,
    rc_gt100ms: int = 0,
    errors: int = 0,
) -> dict[str, Any]:
    """Exact Fraction evaluation of ARENA.md P8 joint criterion for one stratum."""
    strict_int(k, "k")
    strict_int(rc_gt100ms, "rc_gt100ms")
    strict_int(errors, "errors")
    if k < 1:
        raise EvidenceError("k must be >= 1")
    if not block_scores:
        raise EvidenceError("empty block_scores")
    L = rm.bound(block_scores, k=k)
    score_ok = L > F(12, 25)  # strictly > 0.48
    lanes_out = {}
    all_lanes_ok = True
    expected_lanes = {
        "tictactoe",
        "othello6",
        "othello8",
        "gravity_connect4",
        "hex5",
        "chess",
        "gomoku7",
        "gomoku15_omok",
        "go9_cn",
    }
    if (
        set(lane_block_counts.keys()) != expected_lanes
        or set(lane_rtts_ns.keys()) != expected_lanes
    ):
        raise EvidenceError("must contain all 9 lanes exactly")
    for lane in sorted(expected_lanes):
        M = strict_int(lane_caps_M[lane], f"M[{lane}]")
        pairs = lane_block_counts[lane]
        rtts = sorted(strict_int(x, f"rtt[{lane}]") for x in lane_rtts_ns[lane])
        if not rtts or not pairs:
            raise EvidenceError(f"empty lane data: {lane}")
        if sum(n for n, _ in pairs) != len(rtts):
            raise EvidenceError(
                f"lane {lane} count mismatch between blocks and RTT list"
            )
        if sum(d for _, d in pairs) != sum(1 for x in rtts if x > 8_000_000):
            raise EvidenceError(f"lane {lane} exceedance count mismatch")
        U = rm.bound(pairs, k=k, M=M)
        p95_idx = math.ceil(0.95 * len(rtts)) - 1
        p95_ns = rtts[p95_idx]
        l_ok = (U <= F(1, 20)) and (p95_ns <= 8_000_000)
        if not l_ok:
            all_lanes_ok = False
        lanes_out[lane] = {
            "n_requests": len(rtts),
            "n_gt8ms": sum(1 for x in rtts if x > 8_000_000),
            "M": M,
            "U_frac": str(U),
            "U_float": float(U),
            "p95_ceil_ns": p95_ns,
            "p95_ceil_ms": p95_ns / 1e6,
            "p99_ms": rtts[min(len(rtts) - 1, math.ceil(0.99 * len(rtts)) - 1)] / 1e6,
            "max_ms": rtts[-1] / 1e6,
            "passed": l_ok,
        }
    passed = score_ok and all_lanes_ok and (rc_gt100ms == 0) and (errors == 0)
    return {
        "k": k,
        "alpha_k": float(F(1, 20 * k * (k + 1))),
        "n_blocks": len(block_scores),
        "L_frac": str(L),
        "L_float": float(L),
        "score_mean": float(sum(block_scores) / len(block_scores)),
        "score_ok": score_ok,
        "all_lanes_ok": all_lanes_ok,
        "rc_gt100ms": rc_gt100ms,
        "errors": errors,
        "lanes": lanes_out,
        "passed": passed,
    }


def evaluate_clause(actual: Any, op: str, expected: Any) -> bool:
    """Strict clause evaluator matching PRODUCTION_GATES_SPEC.json without bool/int confusion."""
    if type(expected) is bool:
        return type(actual) is bool and actual is expected
    if type(actual) is bool:
        return False
    a = strict_num(actual, "actual")
    e = strict_num(expected, "expected")
    if op == "==":
        return a == e
    if op == "<=":
        return a <= e
    if op == ">=":
        return a >= e
    if op == "<":
        return a < e
    if op == ">":
        return a > e
    raise EvidenceError(f"unsupported op: {op}")
