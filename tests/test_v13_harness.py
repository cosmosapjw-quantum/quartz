"""QUARTZ v1.3 Unit Tests for C02 (runtime_env), C03 (evidence_validator), C05 (train_adapter), and L02 (models_v13)."""

from __future__ import annotations

import json
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.evidence_validator import (
    EvidenceError,
    evaluate_clause,
    evaluate_p8_stratum,
    load_strict_json,
    validate_move_record,
    validate_schedule_join,
    validate_split_disjoint,
    validate_terminal_games,
)
from tools.v13.models_v13 import cov_direction_explicit_matrix, cov_direction_fp32
from tools.v13.runtime_env import (
    LeaseError,
    derive_seed,
    load_checkpoint_verified,
    run_lease,
    save_checkpoint_atomic,
    verify_external_ack,
)
from tools.v13.train_adapter import (
    check_ce_normalization,
    compute_panel_cache_key,
    exact_rules_state_key,
    split_whole_games_disjoint,
    verify_cache_reusable,
)


def test_c02_lease_exclusive_and_release():
    with tempfile.TemporaryDirectory() as td:
        ld = Path(td) / "leases"
        with run_lease(ld, "r1", "C02"):
            with pytest.raises(LeaseError):
                with run_lease(ld, "r2", "C02"):
                    pass
        # Re-acquirable after release
        with run_lease(ld, "r3", "C02"):
            pass


def test_c02_checkpoint_corruption_rejected_and_seed_disjoint():
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "ckpt.json"
        save_checkpoint_atomic(cp, {"step": 5, "loss": 0.25})
        assert load_checkpoint_verified(cp)["step"] == 5
        cp.write_text(cp.read_text().replace("0.25", "0.99"))
        with pytest.raises(ValueError, match="hash mismatch"):
            load_checkpoint_verified(cp)
    assert derive_seed("ns", "dev", 0) != derive_seed("ns", "confirm", 0)


def test_c02_external_ack_check():
    import hashlib

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "journal.jsonl"
        ap = Path(td) / "ack.json"
        line = b'{"node":"N00","state":"DONE"}\n'
        jp.write_bytes(line)
        tip = hashlib.sha256(line.rstrip(b"\n")).hexdigest()
        ap.write_text(json.dumps({"tip": tip}))
        assert verify_external_ack(ap, jp)["tip"] == tip
        ap.write_text(json.dumps({"tip": "0" * 64}))
        with pytest.raises(ValueError, match="journal tip"):
            verify_external_ack(ap, jp)


def test_c03_strict_json_and_bool_int_rejection():
    with pytest.raises(EvidenceError, match="duplicate"):
        load_strict_json('{"a":1,"a":2}')
    with pytest.raises(EvidenceError, match="invalid JSON constant"):
        load_strict_json('{"a":NaN}')
    assert evaluate_clause(True, "==", 1) is False
    assert evaluate_clause(1, "==", True) is False
    assert evaluate_clause(True, "==", True) is True
    assert evaluate_clause(0.48, ">", 0.48) is False


def test_c03_move_record_rejects_bad_sha_nan_time_inversion_and_missing_vp():
    good = {
        "key": "k1",
        "side": "rc",
        "lane": "tictactoe",
        "rtt_ns": 1000,
        "t_send_mono_ns": 100,
        "t_recv_mono_ns": 1100,
        "binary_sha256": "b" * 64,
        "evaluator_sha256": "e" * 64,
        "observer_sha256": "o" * 64,
        "response": {
            "evaluator_loaded": True,
            "evaluator_sha256": "e" * 64,
            "sims_total": 16,
            "blocks": 1,
            "gpu_blocks": 1,
            "request_wall_ms": 1.0,
            "visit_probs": [[0, 0.6], [1, 0.4]],
        },
    }
    validate_move_record(good, expected_eval_sha="e" * 64, expected_obs_sha="o" * 64)
    # Missing visit_probs
    bad_vp = json.loads(json.dumps(good))
    bad_vp["response"].pop("visit_probs")
    with pytest.raises(EvidenceError, match="visit_probs"):
        validate_move_record(bad_vp)
    # Time inversion
    bad_t = json.loads(json.dumps(good))
    bad_t["t_recv_mono_ns"] = 50
    with pytest.raises(EvidenceError, match="time inversion"):
        validate_move_record(bad_t)
    # Stale evaluator SHA
    with pytest.raises(EvidenceError, match="evaluator SHA"):
        validate_move_record(good, expected_eval_sha="f" * 64)
    # Bool as int cost
    bad_b = json.loads(json.dumps(good))
    bad_b["response"]["sims_total"] = True
    with pytest.raises(EvidenceError, match="strict int"):
        validate_move_record(bad_b)
    # Missing schedule / duplicate / non-terminal / split leak
    with pytest.raises(EvidenceError, match="missing"):
        validate_schedule_join(["g1", "g2"], [{"game_id": "g1"}])
    with pytest.raises(EvidenceError, match="duplicate"):
        validate_schedule_join(["g1"], [{"game_id": "g1"}, {"game_id": "g1"}])
    with pytest.raises(EvidenceError, match="non-terminal"):
        validate_terminal_games(
            [{"game_id": "g1", "terminal": False, "status": "draw"}]
        )
    with pytest.raises(EvidenceError, match="leakage"):
        validate_split_disjoint({"a", "b"}, {"b", "c"})


def test_c03_p8_stratum_exact_boundaries():
    lanes = [
        "tictactoe",
        "othello6",
        "othello8",
        "gravity_connect4",
        "hex5",
        "chess",
        "gomoku7",
        "gomoku15_omok",
        "go9_cn",
    ]
    # 192 blocks with 0 exceedances must FAIL U <= 0.05
    scores = [F(1, 2)] * 192
    counts = {l: [(50, 0)] * 192 for l in lanes}
    rtts = {l: [4_000_000] * (50 * 192) for l in lanes}
    caps = {l: 450 for l in lanes}
    res = evaluate_p8_stratum(scores, counts, rtts, caps, k=1)
    assert res["passed"] is False and all(not res["lanes"][l]["passed"] for l in lanes)


def test_c05_composite_cache_key_and_whole_game_split():
    kw = dict(
        binary_sha256="b" * 64,
        model_sha256="m" * 64,
        observer_sha256="o" * 64,
        games_tree_sha="g" * 64,
        profile={"budget_scope": "request", "budget_us": 8000, "reserve_us": 1250},
        lane="tictactoe",
        seed=1,
        n_games=16,
        ctrl_mode="quartz_prod",
        obs_kind="plastic_ctm",
    )
    k0 = compute_panel_cache_key(**kw)
    assert k0 != compute_panel_cache_key(
        **{**kw, "profile": {"budget_scope": "search", "budget_us": 3000}}
    )
    assert k0 != compute_panel_cache_key(**{**kw, "model_sha256": "x" * 64})
    assert k0 != compute_panel_cache_key(**{**kw, "binary_sha256": "y" * 64})
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "p.meta.json"
        dp = Path(td) / "p.jsonl.gz"
        dp.write_bytes(b"fake")
        mp.write_text(
            json.dumps({"cache_key": k0, "n_games": 16, "data_sha256": "wrong"})
        )
        assert verify_cache_reusable(mp, k0, 16) is False
    # CE normalization checks
    check_ce_normalization([0.2, 0.8], 2)
    with pytest.raises(ValueError, match="unnormalized"):
        check_ce_normalization([0.2, 0.2], 2)
    # Whole-game split removes entire game on overlap
    r1 = {"player": 1, "planes": [1.0] * 9, "legal": [0, 1]}
    r2 = {"player": -1, "planes": [0.0] * 9, "legal": [1]}
    r3 = {"player": 1, "planes": [0.5] * 9, "legal": [0, 1]}
    forb_ex = {exact_rules_state_key("tictactoe", r1)}
    kept, aud = split_whole_games_disjoint(
        "tictactoe", [[r1, r2], [r3]], forb_ex, set()
    )
    assert len(kept) == 1 and aud["dropped_exact_games"] == 1


def test_l02_cov_direction_invariants_and_gradients():
    torch.manual_seed(20261220)
    c = torch.randn(4, 16, 32, requires_grad=True)
    h_fast = cov_direction_fp32(c)
    h_ref = cov_direction_explicit_matrix(c)
    assert torch.allclose(h_fast, h_ref, atol=1e-5, rtol=1e-5)

    # Spectral norm bound ||h|| <= ||mu||
    mu = c.detach().mean(dim=1)
    assert torch.all(
        torch.linalg.norm(h_fast.detach(), dim=-1)
        <= torch.linalg.norm(mu, dim=-1) + 1e-5
    )

    # Slot permutation invariance
    perm = torch.randperm(16)
    assert torch.allclose(h_fast, cov_direction_fp32(c[:, perm, :]), atol=1e-5)

    # Exact slot duplication invariance
    c_dup = torch.cat([c.detach(), c.detach()], dim=1)
    assert torch.allclose(h_fast.detach(), cov_direction_fp32(c_dup), atol=1e-5)

    # Zero-variance collapse & mu=0 yield exact 0
    c_col = torch.full((2, 16, 32), 0.5)
    assert torch.equal(cov_direction_fp32(c_col), torch.zeros(2, 32))
    c_zmean = c.detach() - mu.unsqueeze(1)
    assert torch.allclose(cov_direction_fp32(c_zmean), torch.zeros(4, 32), atol=1e-6)

    # Identical mean and diagonal variance, opposite off-diagonal covariance must diverge!
    c_pos = torch.tensor([[[2.0, 2.0], [0.0, 0.0]]])
    c_neg = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    assert torch.allclose(c_pos.mean(1), c_neg.mean(1))
    assert torch.allclose(c_pos.var(1, unbiased=False), c_neg.var(1, unbiased=False))
    assert not torch.allclose(cov_direction_fp32(c_pos), cov_direction_fp32(c_neg))

    # Finite gradient through small denominator
    c_small = (torch.randn(2, 16, 32) * 1e-4 + 1.0).requires_grad_(True)
    loss = cov_direction_fp32(c_small).square().sum()
    loss.backward()
    assert torch.isfinite(c_small.grad).all()
