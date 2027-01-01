"""QUARTZ v1.3 C05/L01 Strict Training Self-Play & Cache Adapter.

Fixes v1.2 `tools/quartz174/train.py` defects:
1. Never hardcodes a 3ms selfplay budget; requires explicit manifest specifying budget_scope, budget_us,
   budget_reserve_us, hard_budget, and verifies real server move responses carry matching profile!
2. Composite cache key binds (binary_sha256, model_sha256, observer_sha256, rules_sha256,
   profile_json, seed, schema_version, n_games) — rejects n_games-only cache reuse, checkpoint
   aliases, and cross-scope pooling!
3. Enforces strict whole-game trajectory splitting and cross-generation exact+rules+symmetry
   deduplication against frozen eval sets.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SRC = Path(__file__).resolve().parents[2]
DOC173 = SRC / "docs/research/quartz_origin173_prod_release_20261214"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from tools.quartz174.split import (
    GAME_SYMMETRY_GROUP,
    LANE_ACTIONS,
    symmetry_orbit_key_v174,
)  # noqa: E402
from tools.v13.client_v13 import PersistentServerV13  # noqa: E402
from tools.v13.worker_v13 import (
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServerV13,
    load_checkpoint_file,
    load_sample_item,
    make_worker173,
)  # noqa: E402

SCHEMA_VERSION = "quartz_v13_selfplay_panel/1"


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compute_panel_cache_key(
    *,
    binary_sha256: str,
    model_sha256: str,
    observer_sha256: str,
    games_tree_sha: str,
    profile: dict[str, Any],
    lane: str,
    seed: int,
    n_games: int,
    ctrl_mode: str,
    obs_kind: str,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    payload = {
        "schema_version": schema_version,
        "binary_sha256": binary_sha256,
        "model_sha256": model_sha256,
        "observer_sha256": observer_sha256,
        "games_tree_sha": games_tree_sha,
        "profile": profile,
        "lane": lane,
        "seed": int(seed),
        "n_games": int(n_games),
        "ctrl_mode": ctrl_mode,
        "obs_kind": obs_kind,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_cache_reusable(
    meta_path: Path, expected_key: str, expected_n_games: int
) -> bool:
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("cache_key") != expected_key:
        return False
    if int(meta.get("n_games", -1)) != int(expected_n_games):
        return False
    data_p = meta_path.with_suffix(".jsonl.gz")
    if not data_p.is_file():
        return False
    if sha256_file(data_p) != meta.get("data_sha256"):
        return False
    return True


def exact_rules_state_key(lane: str, r: dict[str, Any]) -> tuple[Any, ...]:
    """Exact state key incorporating planes, player, legal moves, and rule metadata (pass/ko/castling/rep)."""
    arr = np.asarray(r["planes"], dtype=np.float32)
    extra = (
        int(r.get("passes", 0)),
        int(r.get("ko_point", -1)),
        str(r.get("fen", "")),
        str(r.get("go_ruleset", "")),
        float(r.get("komi", 0.0)),
    )
    return (
        lane,
        int(r["player"]),
        arr.tobytes(),
        tuple(sorted(int(a) for a in r["legal"])),
        extra,
    )


def split_whole_games_disjoint(
    lane: str,
    games_rows: list[list[dict[str, Any]]],
    forbidden_exact: set[Any],
    forbidden_sym: set[Any],
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Filter at the WHOLE-GAME trajectory level: if any row in a game overlaps forbidden_exact
    or forbidden_sym (e.g. eval pool or prior generation), exclude the entire game."""
    kept = []
    dropped_exact = 0
    dropped_sym = 0
    for g_rows in games_rows:
        bad_ex = any(exact_rules_state_key(lane, r) in forbidden_exact for r in g_rows)
        if bad_ex:
            dropped_exact += 1
            continue
        bad_sy = any(symmetry_orbit_key_v174(lane, r) in forbidden_sym for r in g_rows)
        if bad_sy:
            dropped_sym += 1
            continue
        kept.append(g_rows)
    return kept, {
        "lane": lane,
        "input_games": len(games_rows),
        "kept_games": len(kept),
        "dropped_exact_games": dropped_exact,
        "dropped_sym_games": dropped_sym,
    }


def check_ce_normalization(pi: list[float], legal_len: int) -> None:
    arr = np.asarray(pi, dtype=np.float64)
    if arr.shape != (legal_len,):
        raise ValueError(f"pi length {arr.shape} != legal_len {legal_len}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite pi")
    if float(arr.min()) < -1e-6:
        raise ValueError(f"negative pi entry: {arr.min()}")
    if abs(float(arr.sum()) - 1.0) > 1e-3:
        raise ValueError(f"unnormalized pi sum: {arr.sum()}")


def run_tiny_server_request_p8_roundtrip(
    bin_path: Path,
    ckpt_path: Path,
    obs_path: Path,
    lane: str = "tictactoe",
    *,
    protocol_mode: str = "v13",
) -> dict[str, Any]:
    """Verify server-layer P8 request self-play round-trip returns real request/reserve/evaluator fields."""
    net, ckpt_sha, key = load_checkpoint_file(ckpt_path)
    obs_sha = sha256_file(obs_path)
    worker = make_worker173(
        net, lane, load_sample_item(lane), batch_tiers=DEFAULT_BATCH_TIERS_173
    )
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        sock = str(Path(td) / "rt.sock")
        gs = SocketGpuServerV13(
            worker, sock, key, ckpt_sha, protocol_mode=protocol_mode
        )
        srv = PersistentServerV13(
            bin_path, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"}
        )
        try:
            cfg = srv.send(
                {
                    "cmd": "configure_prod",
                    "lane": lane,
                    "gpu_spec": f"bin_io_fast_unix:{sock}",
                    "evaluator_path": str(ckpt_path),
                    "observer_path": str(obs_path),
                    "require_evaluator": True,
                    "clear_cache": True,
                }
            )
            assert cfg["response"].get("configured") is True, cfg
            mv = srv.send(
                {
                    "cmd": "move",
                    "game": lane,
                    "moves": [],
                    "controller_mode": "quartz_prod",
                    "budget_scope": "request",
                    "budget_us": 8000,
                    "budget_reserve_us": 1250,
                    "hard_budget": True,
                    "require_evaluator": True,
                    "include_visit_probs": True,
                    "seed": 174,
                }
            )
            r = mv["response"]
            assert r.get("budget_scope") == "request", r
            assert r.get("budget_us") == 8000, r
            assert r.get("budget_reserve_us") == 1250, r
            assert r.get("clock") == "wall", r
            assert r.get("evaluator_sha256") == ckpt_sha, r
            assert r.get("observer_sha256") == obs_sha, r
            assert (
                isinstance(r.get("visit_probs"), list) and len(r["visit_probs"]) > 0
            ), r
            return {
                "lane": lane,
                "rtt_ms": mv["rtt_ms"],
                "request_wall_ms": r["request_wall_ms"],
                "chosen_idx": r["chosen_idx"],
                "sims_total": r["sims_total"],
                "evaluator_sha256": r["evaluator_sha256"],
                "observer_sha256": r["observer_sha256"],
            }
        finally:
            srv.close()
            gs.close()
            del worker, net
