"""QUARTZ v1.3 C05/G01/V01 Paired Isolated Server Arena Adapter.

Enforces:
- Separate server process and separate Unix GPU worker per arm (`rc` vs `ref`).
- Identical checkpoint SHA-256 & LOFGO observer SHA-256 on both arms in every match.
- Per-game TT and observer reset (`configure_prod` with `clear_cache: true`).
- Exact swapped-color opening pairs with canonical opening hash.
- Exact client `CLOCK_MONOTONIC` ns RTT per move paired with move outcomes.
- Strictly refuses cross-play between mismatched evaluators or silent fallback.
"""

from __future__ import annotations

import gc
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import sys

SRC = Path(__file__).resolve().parents[2]
DOC173 = SRC / "docs/research/quartz_origin173_prod_release_20261214"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from tools.v13.client_v13 import PersistentServerV13  # noqa: E402
from tools.v13.worker_v13 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServerV13,
    load_checkpoint_file,
    load_sample_item,
    make_worker173,
    sha256_file,
)


def opening_canonical_hash(lane: str, moves: list[Any]) -> str:
    return hashlib.sha256(
        f"{lane}:{json.dumps(moves, separators=(',', ':'))}".encode("utf-8")
    ).hexdigest()


def sample_openings_from_server(
    bin_path: Path, lane: str, n_pairs: int, seed: int
) -> list[dict[str, Any]]:
    srv = PersistentServerV13(bin_path)
    out: list[dict[str, Any]] = []
    rem = int(n_pairs)
    chunk_idx = 0
    try:
        while rem > 0:
            take = min(2048, rem)
            cseed = (int(seed) + chunk_idx * 1000003) & 0x3FFFFFFF
            r = srv.send(
                {
                    "cmd": "sample_openings",
                    "lane": lane,
                    "n_pairs": int(take),
                    "seed": int(cseed),
                }
            )
            resp = r["response"]
            if "error" in resp:
                raise RuntimeError(f"sample_openings failed for {lane}: {resp}")
            for item in resp["openings"]:
                cp = dict(item)
                cp["pair_id"] = len(out)
                out.append(cp)
            rem -= take
            chunk_idx += 1
        return out
    finally:
        srv.close()


MAX_PLIES_CAP = {
    "tictactoe": 9,
    "othello6": 64,
    "othello8": 120,
    "gravity_connect4": 42,
    "hex5": 25,
    "gomoku7": 49,
    "gomoku15_omok": 225,
    "chess": 680,
    "go9_cn": 900,
}


class PairedArenaSession:
    """Manages two isolated (server, gpu_worker) arms sharing the exact same checkpoint & observer."""

    def __init__(
        self,
        *,
        lane: str,
        rc_bin: Path,
        ref_bin: Path,
        ckpt_path: Path,
        obs_path: Path,
        rc_protocol: str = "v13",
        ref_protocol: str = "legacy170",
        rc_env: dict[str, str] | None = None,
        ref_env: dict[str, str] | None = None,
        warmup_requests: int = 32,
        trace_dir: Path | None = None,
        shared_model: tuple[Any, str, int] | None = None,
        external_rc_sock: str | None = None,
        external_ref_sock: str | None = None,
        ckpt_sha_override: str | None = None,
    ):
        self.lane = lane
        self.rc_bin = Path(rc_bin)
        self.ref_bin = Path(ref_bin)
        self.ckpt_path = Path(ckpt_path)
        self.obs_path = Path(obs_path)
        self.rc_bin_sha = sha256_file(self.rc_bin)
        self.ref_bin_sha = sha256_file(self.ref_bin)
        self.obs_sha = sha256_file(self.obs_path)
        self._td = tempfile.TemporaryDirectory(prefix=f"q13_arena_{lane}_")
        if external_rc_sock is not None and external_ref_sock is not None:
            self._owns_net = False
            self.net = None
            self.ckpt_sha = ckpt_sha_override or sha256_file(self.ckpt_path)
            self.key = 0
            self.rc_worker = None
            self.ref_worker = None
            self.rc_gs = None
            self.ref_gs = None
            self.rc_sock = external_rc_sock
            self.ref_sock = external_ref_sock
        else:
            self._owns_net = shared_model is None
            if shared_model is not None:
                self.net, self.ckpt_sha, self.key = shared_model
            else:
                self.net, self.ckpt_sha, self.key = load_checkpoint_file(self.ckpt_path)

            sample_item = load_sample_item(lane)
            self.rc_worker = make_worker173(
                self.net, lane, sample_item, batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            self.ref_worker = make_worker173(
                self.net, lane, sample_item, batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            td = Path(self._td.name)
            rc_trace = (trace_dir / f"{lane}_rc_worker.jsonl") if trace_dir else None
            ref_trace = (trace_dir / f"{lane}_ref_worker.jsonl") if trace_dir else None
            self.rc_sock = str(td / "rc.sock")
            self.ref_sock = str(td / "ref.sock")
            self.rc_gs = SocketGpuServerV13(
                self.rc_worker,
                self.rc_sock,
                self.key,
                self.ckpt_sha,
                protocol_mode=rc_protocol,
                trace_path=rc_trace,
            )
            self.ref_gs = SocketGpuServerV13(
                self.ref_worker,
                self.ref_sock,
                self.key,
                self.ckpt_sha,
                protocol_mode=ref_protocol,
                trace_path=ref_trace,
            )

        base_env = {
            "Q170_CACHE_FAST": "1",
            "QUARTZ173_PROD": "1",
            "OMP_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        }
        self.rc_srv = PersistentServerV13(
            self.rc_bin, env={**base_env, **(rc_env or {})}
        )
        self.ref_srv = PersistentServerV13(
            self.ref_bin, env={**base_env, **(ref_env or {})}
        )
        self._configure_arm(self.rc_srv, self.rc_sock)
        self._configure_arm(self.ref_srv, self.ref_sock)
        if warmup_requests > 0:
            self._warmup(warmup_requests)

    def _configure_arm(self, srv: PersistentServerV13, sock_path: str) -> None:
        r = srv.send(
            {
                "cmd": "configure_prod",
                "lane": self.lane,
                "gpu_spec": f"bin_io_fast_unix:{sock_path}",
                "evaluator_path": str(self.ckpt_path),
                "observer_path": str(self.obs_path),
                "require_evaluator": True,
                "clear_cache": True,
            }
        )["response"]
        if r.get("configured") is not True:
            raise RuntimeError(f"configure_prod failed: {r}")
        if (
            r.get("evaluator_sha256") != self.ckpt_sha
            or r.get("observer_sha256") != self.obs_sha
        ):
            raise RuntimeError(f"configure_prod SHA mismatch: {r}")

    def _reset_game(self, srv: PersistentServerV13) -> None:
        r = srv.send({"cmd": "configure_prod", "clear_cache": True})["response"]
        if r.get("configured") is not True:
            raise RuntimeError(f"clear_cache failed: {r}")

    def _warmup(self, n: int) -> None:
        for i in range(n):
            for srv in (self.rc_srv, self.ref_srv):
                self._reset_game(srv)
                srv.send(
                    {
                        "cmd": "move",
                        "game": self.lane,
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_scope": "request",
                        "budget_us": 8000,
                        "budget_reserve_us": 1250,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "seed": 99000 + i,
                    }
                )

    def play_game(
        self,
        *,
        opening: dict[str, Any],
        rc_player: int,  # +1 (first player / Black in Go) or -1 (second player / White in Go)
        seed: int,
        budget_scope: str = "request",
        budget_us: int = 8000,
        budget_reserve_us: int | None = 1250,
        rc_ctrl: str = "quartz_prod",
        ref_ctrl: str = "quartz_prod",
        rc_stat_obs: bool = False,
        ref_stat_obs: bool = False,
        virtual_clock_blocks: int | None = None,
        virtual_clock_step_ns: int | None = None,
        max_plies_cap: int | None = None,
        include_visit_probs: bool = False,
        round_idx: int = 0,
        pair_idx: int = 0,
        swap_idx: int = 0,
        stratum: str = "default",
        trial_id: str = "t0",
        evidence_sink=None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        assert rc_player in (-1, 1), f"invalid rc_player: {rc_player}"
        self._reset_game(self.rc_srv)
        self._reset_game(self.ref_srv)
        opening_moves = list(opening["moves"])
        moves = list(opening_moves)
        cur_player = int(opening["next_player"])
        open_plies = int(opening.get("open_plies", len(opening_moves)))
        opening_hash = opening.get("opening_hash") or opening_canonical_hash(
            self.lane, opening_moves
        )
        move_logs: list[dict[str, Any]] = []
        rc_moves = 0
        ref_moves = 0
        cap_hit = False
        terminal = False
        outcome_p1 = 0.0
        cap = MAX_PLIES_CAP[self.lane] if max_plies_cap is None else int(max_plies_cap)
        expected_clock = "virtual" if virtual_clock_blocks is not None else "wall"

        for step in range(cap):
            # Handles Othello passes where `next_player` does NOT flip after a move!
            # For Go, server returns next_player in {1, -1} (or {1, 2}); normalize 2 -> -1.
            norm_cur = -1 if cur_player == 2 else cur_player
            is_rc_turn = norm_cur == rc_player
            side = "rc" if is_rc_turn else "ref"
            srv = self.rc_srv if is_rc_turn else self.ref_srv
            ctrl = rc_ctrl if is_rc_turn else ref_ctrl
            use_stat = rc_stat_obs if is_rc_turn else ref_stat_obs
            bin_sha = self.rc_bin_sha if is_rc_turn else self.ref_bin_sha
            req: dict[str, Any] = {
                "cmd": "move",
                "game": self.lane,
                "moves": moves,
                "controller_mode": ctrl,
                "budget_scope": budget_scope,
                "budget_us": budget_us,
                "hard_budget": True,
                "require_evaluator": True,
                "seed": int(seed + step),
                "include_visit_probs": include_visit_probs,
            }
            if budget_scope == "request" and budget_reserve_us is not None:
                req["budget_reserve_us"] = int(budget_reserve_us)
            if virtual_clock_blocks is not None:
                req["virtual_clock_blocks"] = int(virtual_clock_blocks)
                req["virtual_clock_step_ns"] = int(virtual_clock_step_ns or 500_000)

            if evidence_sink is None:
                res = srv.send(req, timeout_ms=5000.0)
            else:
                prefix = f"{trial_id}/{stratum}/{round_idx}/{self.lane}/{pair_idx}/{swap_idx}/{step}/{side}"
                try:
                    res = srv.send(req, timeout_ms=5000.0, keep_wire=True)
                except Exception as exc:
                    evidence_sink(
                        dict(
                            k=f"{prefix}/{srv.seq}",
                            error=type(exc).__name__,
                            failed=srv.last_failed_wire,
                            rtt_ns="infinite",
                        )
                    )
                    raise
                # Preserve failed replies too. Write before checking the server response.
                evidence_sink(
                    dict(
                        k=f"{prefix}/{res['seq']}",
                        s=side,
                        l=self.lane,
                        r=round_idx,
                        sw=swap_idx,
                        ev=self.ckpt_sha,
                        obs=self.obs_sha,
                        binary=bin_sha,
                        **{key: val for key, val in res.items() if key != "response"},
                    )
                )
            resp = res["response"]
            if "error" in resp:
                raise RuntimeError(
                    f"arena move error lane={self.lane} side={side} step={step}: {resp}"
                )
            if resp.get("evaluator_sha256") != self.ckpt_sha:
                raise RuntimeError(f"evaluator mismatch mid-game: {resp}")
            if use_stat:
                if (
                    resp.get("observer_kind") != "stat"
                    or resp.get("observer_sha256") is not None
                ):
                    raise RuntimeError(f"expected stat observer mid-game: {resp}")
                obs_logged = "stat"
            else:
                if resp.get("observer_sha256") != self.obs_sha:
                    raise RuntimeError(f"observer mismatch mid-game: {resp}")
                obs_logged = self.obs_sha
            if (
                resp.get("evaluator_loaded") is not True
                or resp.get("clock") != expected_clock
            ):
                raise RuntimeError(
                    f"invalid live GPU {expected_clock} response: {resp}"
                )

            key = f"{trial_id}/{stratum}/{round_idx}/{self.lane}/{pair_idx}/{swap_idx}/{step}/{side}/{res['seq']}"
            move_logs.append(
                {
                    "key": key,
                    "side": side,
                    "lane": self.lane,
                    "round": round_idx,
                    "pair": pair_idx,
                    "swap": swap_idx,
                    "ply": step,
                    "rtt_ns": res["rtt_ns"],
                    "ser_ns": res["ser_ns"],
                    "parse_ns": res["parse_ns"],
                    "e2e_ns": res["e2e_ns"],
                    "t_send_mono_ns": res["t_send_mono_ns"],
                    "t_recv_mono_ns": res["t_recv_mono_ns"],
                    "binary_sha256": bin_sha,
                    "evaluator_sha256": self.ckpt_sha,
                    "observer_sha256": obs_logged,
                    "response": {
                        k: resp.get(k)
                        for k in (
                            "move",
                            "chosen_idx",
                            "move_str",
                            "sims_total",
                            "blocks",
                            "gpu_blocks",
                            "focus_blocks",
                            "wall_ms",
                            "request_wall_ms",
                            "prefetch0_ms",
                            "block0_ms",
                            "block0_overrun",
                            "deadline_miss",
                            "request_deadline_miss",
                            "early_stopped",
                            "evaluator_loaded",
                            "evaluator_sha256",
                            "observer_sha256",
                            "clock",
                            "budget_scope",
                            "budget_us",
                            "budget_reserve_us",
                            "search_budget_us",
                            "optional_skipped",
                            "root_value",
                            "visit_probs",
                            "next_player",
                            "next_is_terminal",
                            "next_legal_count",
                        )
                        if k in resp
                    },
                }
            )
            if is_rc_turn:
                rc_moves += 1
            else:
                ref_moves += 1
            if evidence_sink is not None and (
                resp.get("budget_scope") != "request"
                or resp.get("budget_us") != 8000
                or resp.get("budget_reserve_us") != 1250
            ):
                raise ValueError("inconsistent P8 response")
            tok = resp["move_str"] if self.lane == "chess" else int(resp["chosen_idx"])
            moves.append(tok)
            omok_no_legal_draw = (
                self.lane == "gomoku15_omok"
                and resp.get("next_is_terminal") is False
                and type(resp.get("next_legal_count")) is int
                and resp.get("next_legal_count") == 0
                and resp.get("next_player") == 1
                and resp.get("next_outcome_p1") == 0
            )
            if (
                resp.get("next_is_terminal") is True
                or int(resp.get("next_legal_count", 1)) == 0
            ):
                if evidence_sink is not None and not (
                    (
                        resp.get("next_is_terminal") is True
                        and resp.get("next_outcome_p1") in (-1, 0, 1)
                    )
                    or omok_no_legal_draw
                ):
                    raise ValueError("terminal result missing")
                terminal = True
                outcome_p1 = (
                    float(resp.get("next_outcome_p1", 0.0))
                    if resp.get("next_is_terminal") is True
                    else 0.0
                )
                break
            cur_player = int(resp["next_player"])
        else:
            cap_hit = True

        rc_val = outcome_p1 * float(rc_player)
        if not terminal:
            status = "incomplete"
            score = 0.0
        elif rc_val > 0.5:
            status = "win"
            score = 1.0
        elif rc_val < -0.5:
            status = "loss"
            score = 0.0
        else:
            status = "draw"
            score = 0.5
        game_rec = {
            "game_id": f"{trial_id}/{stratum}/{round_idx}/{self.lane}/{pair_idx}/{swap_idx}",
            "lane": self.lane,
            "round": round_idx,
            "pair": pair_idx,
            "swap": swap_idx,
            "opening_hash": opening_hash,
            "open_plies": open_plies,
            "rc_player": rc_player,
            "rc_is_p1": rc_player == 1,
            "terminal": terminal,
            "cap_hit": cap_hit,
            "status": status,
            "score": score,
            "outcome_p1": outcome_p1,
            "rc_moves": rc_moves,
            "ref_moves": ref_moves,
            "moves": moves,
            "rc_bin_sha256": self.rc_bin_sha,
            "ref_bin_sha256": self.ref_bin_sha,
            "evaluator_sha256": self.ckpt_sha,
            "observer_sha256": self.obs_sha,
        }
        return game_rec, move_logs

    def close(self) -> None:
        for srv in (self.rc_srv, self.ref_srv):
            try:
                srv.close()
            except Exception:
                pass
        for gs in (self.rc_gs, self.ref_gs):
            if gs is not None:
                try:
                    gs.close()
                except Exception:
                    pass
        self._td.cleanup()
        had_gpu = (
            self.rc_worker is not None or self.ref_worker is not None or self._owns_net
        )
        self.rc_worker = None
        self.ref_worker = None
        if self._owns_net:
            self.net = None
        if had_gpu:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            except Exception:
                pass
