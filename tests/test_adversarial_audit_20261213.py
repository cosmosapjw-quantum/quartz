"""Comprehensive adversarial audit tests for:
1. Rust & Python game-engine rule compliance (Gomoku15/Renju/Omok/Caro, Chess, Go).
2. Gomoku Fair Opening Generator, dedicated `gomoku15_free_fair` mode, and non-Renju option.
3. Self-contained, anchor-free Whole-History BT-MLE ELO rating system.
4. Training & fair ablation pipeline controls (odd-ply value sign, isolated RNG,
   D4 symmetry equivariance, matched-init `--fair-ablation` contract).
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quartz.elo import (
    SelfContainedEloLadder,
    elo_delta_to_expected_score,
    extract_color_swapped_pair_scores,
    fit_bradley_terry_elo,
    paired_or_trinomial_score_stats,
)
from quartz.encoders import ENCODERS, get_encoder
from quartz.evaluation import (
    AnchorEntry,
    AnchorManifest,
    GameRecord,
    MatchRunner,
    PromotionConfig,
    PromotionGate,
    RatingLadder,
    ScaleCalibrator,
    TrainingEvaluator,
    binomial_p_value,
    tally_match,
)
from quartz.fair_openings import (
    FAIR_OPENING_ALLOWED_GAMES,
    FairOpeningConfig,
    d4_canonical_key,
    generate_fair_opening,
    generate_fair_opening_book,
    load_or_generate_opening_book,
    validate_fair_opening_option,
)
from quartz.game_adapters import GoGameAdapter, GomokuGameAdapter
from quartz.replay import ReplayBuffer, _apply_d4_to_example
from quartz.selfplay_runtime import decode_streamed_selfplay_game, rust_search_options
from quartz.training_catalog import (
    GAME_CONFIGS,
    GOMOKU15_VARIANTS,
    apply_config_overrides,
)


def _load_ablation_module():
    path = ROOT / "scripts" / "ablation_study.py"
    spec = importlib.util.spec_from_file_location("ablation_audit_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ═══════════════════════════════════════════════════════
# § 1. Adversarial Game-Engine Rule Compliance Tests
# ═══════════════════════════════════════════════════════


def test_python_renju_rif_92_93_parity():
    N = 15

    # 1. Dead three (blocked by White on one side): W(7,3) B(7,4) B(7,5) [7,6] _ _
    #    plus vertical open three B(5,6), B(6,6) -> ONLY 1 active three -> LEGAL!
    g = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    g._board[7 * N + 3] = -1
    g._board[7 * N + 4] = 1
    g._board[7 * N + 5] = 1
    g._board[5 * N + 6] = 1
    g._board[6 * N + 6] = 1
    g._player = 1
    assert not g.is_forbidden(7 * N + 6)
    assert (7 * N + 6) in g.legal_moves()

    # 2. Off-by-5 overline trap: B(7,2) _(7,3) B(7,4) B(7,5) B(7,6) [7,7] W(7,8)
    #    plus vertical four B(4,7) B(5,7) B(6,7) -> horizontal is NOT a four -> LEGAL!
    g2 = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    for c in (2, 4, 5, 6):
        g2._board[7 * N + c] = 1
    g2._board[7 * N + 8] = -1
    for r in (4, 5, 6):
        g2._board[r * N + 7] = 1
    g2._player = 1
    assert not g2.is_forbidden(7 * N + 7)

    # 3. Single-line double-four: B(7,3) _(7,4) B(7,5) B(7,6) [7,7] _(7,8) B(7,9) -> FORBIDDEN!
    g3 = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    for c in (3, 5, 6, 9):
        g3._board[7 * N + c] = 1
    g3._player = 1
    assert g3.is_forbidden(7 * N + 7)
    assert (7 * N + 7) not in g3.legal_moves()
    with pytest.raises(ValueError, match="forbidden"):
        g3.apply_move(7 * N + 7)

    # 4. RIF 9.3 recursive false-three (pseudo-three):
    #    pos=(7,7) has vertical open three B(6,7),B(8,7) and horizontal gap-three
    #    B(7,5),_(7,6),[7,7],B(7,8) whose UNIQUE Straight-Four promotion q=(7,6)
    #    is itself a 4-4 forbidden move via B(4,6),B(5,6),B(8,6) -> (7,7) is LEGAL!
    g4 = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    g4._board[6 * N + 7] = 1
    g4._board[8 * N + 7] = 1
    g4._board[7 * N + 5] = 1
    g4._board[7 * N + 8] = 1
    g4._board[4 * N + 6] = 1
    g4._board[5 * N + 6] = 1
    g4._board[8 * N + 6] = 1
    g4._player = 1
    assert not g4.is_forbidden(7 * N + 7)


def test_python_omok_and_caro_edge_rules():
    N = 15
    # Omok: W _ B B B _ W counts as Omok 3-3 (forbidden) while Renju allows it
    g_omok = GomokuGameAdapter(15, 5, variant="gomoku15_omok")
    g_renju = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    for g in (g_omok, g_renju):
        g._board[7 * N + 4] = -1
        g._board[7 * N + 6] = 1
        g._board[7 * N + 8] = 1
        g._board[7 * N + 10] = -1
        g._board[6 * N + 7] = 1
        g._board[8 * N + 7] = 1
        g._player = 1
    assert g_omok.is_forbidden(7 * N + 7)
    assert not g_renju.is_forbidden(7 * N + 7)

    # Caro: | B B B B B W (edge + opponent) does NOT win; | B B B B B _ DOES win
    g_caro = GomokuGameAdapter(15, 5, variant="gomoku15_caro")
    for c in range(4):
        g_caro._board[7 * N + c] = 1
    g_caro._board[7 * N + 5] = -1
    g_caro._player = 1
    g_caro.apply_move(7 * N + 4)
    assert not g_caro.is_terminal()

    g_caro2 = GomokuGameAdapter(15, 5, variant="gomoku15_caro")
    for c in range(4):
        g_caro2._board[7 * N + c] = 1
    g_caro2._player = 1
    g_caro2.apply_move(7 * N + 4)
    assert g_caro2.is_terminal() and g_caro2.outcome_for_black() == 1.0


def test_go_adapter_snapback_does_not_set_ko_point():
    # Multi-stone group capturing 1 stone with 1 liberty is a snapback, NOT a ko.
    g = GoGameAdapter(board_size=5, ruleset="chinese")
    # Build a 2-stone Black group (0,1)+(0,2) capturing lone White stone at (0,0):
    # W(0,0) has neighbors (0,1)=empty and (1,0)=B -> lone White stone in atari.
    # Surrounding W at (1,1), (1,2), (0,3), (2,0) leaves {(0,1),(0,2)} with ONLY liberty (0,0).
    g._board[0 * 5 + 0] = -1  # W (0,0)
    g._board[1 * 5 + 0] = 1  # B (1,0)
    g._board[0 * 5 + 2] = 1  # B (0,2)
    g._board[0 * 5 + 3] = -1  # W (0,3)
    g._board[1 * 5 + 1] = -1  # W (1,1)
    g._board[1 * 5 + 2] = -1  # W (1,2)
    g._board[2 * 5 + 0] = -1  # W (2,0)
    g._player = 1
    g.apply_move(
        1
    )  # B plays (0,1), captures W at (0,0); B group size == 2, libs == {(0,0)}
    assert g._board[0] == 0
    assert g._ko_point is None, (
        "snapback capture by 2-stone group must NOT create a ko ban"
    )
    assert 0 in g.legal_moves(), (
        "White must be legally allowed to recapture immediately in snapback"
    )
    g.apply_move(0)  # White immediately recaptures snapback and removes B(0,1) & B(0,2)
    assert g._board[1] == 0 and g._board[2] == 0


# ═══════════════════════════════════════════════════════
# § 2. Fair Opening Generator, Dedicated Mode & Renju Exclusion
# ═══════════════════════════════════════════════════════


def test_gomoku15_free_fair_mode_and_non_renju_options():
    assert "gomoku15_free_fair" in GOMOKU15_VARIANTS
    assert "gomoku15_free_fair" in GAME_CONFIGS
    assert GAME_CONFIGS["gomoku15_free_fair"]["fair_opening"] is True
    assert "gomoku15_free_fair" in ENCODERS
    assert get_encoder("gomoku15_free_fair").n_actions == 225

    # Every non-Renju Gomoku mode must support fair_opening
    for game_name in sorted(FAIR_OPENING_ALLOWED_GAMES):
        validate_fair_opening_option(game_name, True)
        op = generate_fair_opening(game_name, seed=1234)
        assert len(op["moves"]) >= 2
        assert abs(op["balance_value"]) <= 0.35

    # Pro & LongPro styles
    pro = generate_fair_opening(
        "gomoku15_free",
        FairOpeningConfig(style="pro", min_plies=3, max_plies=3),
        seed=77,
    )
    assert pro["moves"][0] == 112
    r2, c2 = divmod(pro["moves"][2], 15)
    assert max(abs(r2 - 7), abs(c2 - 7)) >= 3

    lp = generate_fair_opening(
        "gomoku15_free",
        FairOpeningConfig(style="long_pro", min_plies=3, max_plies=3),
        seed=77,
    )
    assert lp["moves"][0] == 112
    lr2, lc2 = divmod(lp["moves"][2], 15)
    assert max(abs(lr2 - 7), abs(lc2 - 7)) >= 4

    # D4 uniqueness across book
    book = generate_fair_opening_book("gomoku15_free_fair", count=20, seed=2026)
    assert len(book) == 20
    keys = set()
    for moves in book:
        g = GomokuGameAdapter(15, 5, variant="gomoku15_free")
        for m in moves:
            g.apply_move(m)
        assert not g.is_terminal()
        keys.add(d4_canonical_key(g._board, 15))
    assert len(keys) == 20, "all openings in book must be distinct modulo D4"

    # Renju MUST be strictly rejected everywhere
    with pytest.raises(ValueError, match="Renju"):
        validate_fair_opening_option("gomoku15_renju", True)
    with pytest.raises(ValueError, match="Renju"):
        generate_fair_opening("gomoku15_renju", seed=42)
    with pytest.raises(ValueError, match="Renju"):
        apply_config_overrides(
            dict(GAME_CONFIGS["gomoku15_renju"], _name="gomoku15_renju"),
            {"fair_opening": True},
        )
    with pytest.raises(ValueError, match="Renju"):
        load_or_generate_opening_book("gomoku15_renju", {"fair_opening": True})


def test_rust_server_fair_opening_and_renju_rejection():
    rust_bin = ROOT / "target" / "release" / "mcts_demo"
    if not rust_bin.exists():
        pytest.skip("target/release/mcts_demo not built yet")

    # 1. Renju + fair_opening=true MUST return JSON error
    req_err = json.dumps(
        {
            "cmd": "selfplay",
            "game": "gomoku15_renju",
            "fair_opening": True,
            "iters": 4,
            "n_games": 1,
        }
    )
    proc = subprocess.run(
        [str(rust_bin), "--server"],
        input=req_err + "\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    resp = json.loads(proc.stdout.strip().splitlines()[0])
    assert "error" in resp and "renju" in resp["error"].lower()

    # 2. gomoku15_free_fair runs cleanly with fair openings enabled by default
    req_ok = json.dumps(
        {
            "cmd": "move",
            "game": "gomoku15_free_fair",
            "board": [0] * 225,
            "player": 1,
            "iters": 8,
        }
    )
    proc2 = subprocess.run(
        [str(rust_bin), "--server"],
        input=req_ok + "\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    resp2 = json.loads(proc2.stdout.strip().splitlines()[0])
    assert "move" in resp2 and 0 <= int(resp2["move"]) < 225


# ═══════════════════════════════════════════════════════
# § 3. Self-Contained Anchor-Free ELO Tests
# ═══════════════════════════════════════════════════════


def test_elo_anchor_free_order_and_chunk_invariance():
    # 1. No fake external anchors injected
    ladder = RatingLadder()
    assert len(ladder.players) == 0
    assert "random" not in ladder.players
    assert "search_only" not in ladder.players

    # 2. Order invariance across permutations
    matches = [
        ("A", "B", 65, 10, 25),
        ("B", "C", 70, 5, 25),
        ("A", "C", 85, 5, 10),
        ("C", "D", 60, 10, 30),
        ("B", "D", 75, 10, 15),
    ]
    l_fwd = RatingLadder()
    for m in matches:
        l_fwd.record_match(*m)

    l_rev = RatingLadder()
    for m in reversed(matches):
        l_rev.record_match(*m)

    l_batch = RatingLadder()
    l_batch.update_from_period(matches)

    for p in ("A", "B", "C", "D"):
        assert abs(l_fwd.get(p).mu_elo - l_rev.get(p).mu_elo) < 1e-6
        assert abs(l_fwd.get(p).mu_elo - l_batch.get(p).mu_elo) < 1e-6
        assert abs(l_fwd.get(p).rd_elo - l_rev.get(p).rd_elo) < 1e-6

    # Zero-mean centering without reference_id
    assert abs(sum(l_fwd.get(p).mu_elo for p in ("A", "B", "C", "D"))) < 1e-6

    # 3. Chunk / split invariance: 1x (120, 20, 60) == 10x (12, 2, 6)
    l_one = RatingLadder()
    l_one.record_match("X", "Y", 120, 20, 60)
    l_split = RatingLadder()
    for _ in range(10):
        l_split.record_match("X", "Y", 12, 2, 6)
    assert abs(l_one.get("X").mu_elo - l_split.get("X").mu_elo) < 1e-8
    assert abs(l_one.get("X").rd_elo - l_split.get("X").rd_elo) < 1e-8


def test_elo_logistic_scale_components_intransitivity_and_paired_variance():
    # Exact logistic odds check: expected score for +200 Elo is ~0.759747
    p_200 = elo_delta_to_expected_score(200.0)
    w = int(round(10000 * p_200))
    fit = fit_bradley_terry_elo(
        ["strong", "weak"], [("strong", "weak", float(w), 10000.0)]
    )
    diff = fit["players"]["strong"]["elo"] - fit["players"]["weak"]["elo"]
    assert abs(diff - 200.0) < 1.5

    # Pure-translation ScaleCalibrator never warps slope a != 1
    mf = AnchorManifest(
        anchors=[
            AnchorEntry(id="strong", engine_hash="a", target_elo=100.0),
            AnchorEntry(id="weak", engine_hash="b", target_elo=0.0),
        ]
    )
    ld = RatingLadder()
    ld.record_match("strong", "weak", w, 0, 10000 - w)
    cal = ScaleCalibrator(mf)
    a, _b = cal.calibrate(ld)
    assert a == 1.0

    # Connected component separation
    ld_disc = RatingLadder()
    ld_disc.record_match("A1", "A2", 60, 0, 40)
    ld_disc.record_match("B1", "B2", 60, 0, 40)
    assert ld_disc.get("A1").component_id != ld_disc.get("B1").component_id
    assert ld_disc.pairwise_se("A1", "A2") is not None
    assert ld_disc.pairwise_se("A1", "B1") is None

    # Intransitivity 3-cycle curl detection: A > B > C > A
    cyc = fit_bradley_terry_elo(
        ["A", "B", "C"],
        [("A", "B", 80.0, 100.0), ("B", "C", 80.0, 100.0), ("C", "A", 80.0, 100.0)],
    )
    assert cyc["diagnostics"]["max_triad_elo_curl"] > 400.0
    assert cyc["diagnostics"]["max_edge_prob_residual"] > 0.25

    # Paired color-swapped variance cancellation on heavily biased openings
    records = []
    for k in range(50):
        # Black ALWAYS wins both games -> pair score is identically 0.5!
        records.append(
            GameRecord(
                game_id=f"g{2 * k}",
                engine_black="A",
                engine_white="B",
                outcome="black_win",
                score_black=1.0,
                move_count=30,
                total_time_ms=10.0,
                opening=[112, 113, 127],
            )
        )
        records.append(
            GameRecord(
                game_id=f"g{2 * k + 1}",
                engine_black="B",
                engine_white="A",
                outcome="black_win",
                score_black=1.0,
                move_count=30,
                total_time_ms=10.0,
                opening=[112, 113, 127],
            )
        )
    tally = tally_match(records, "A")
    assert len(tally.pair_scores) == 50
    paired = paired_or_trinomial_score_stats(
        tally.wins, tally.draws, tally.losses, pair_scores=tally.pair_scores
    )
    unpaired = paired_or_trinomial_score_stats(tally.wins, tally.draws, tally.losses)
    assert paired.method == "paired_color_swap_v1"
    assert paired.score_se < unpaired.score_se * 0.35

    # No broken total < 30 cliff in binomial_p_value
    assert binomial_p_value(20, 20, 0.5) < 1e-4


# ═══════════════════════════════════════════════════════
# § 4. Training & Fair Ablation Pipeline Tests
# ═══════════════════════════════════════════════════════


def test_odd_ply_fair_opening_value_sign_and_pre_history_planes():
    cfg = dict(GAME_CONFIGS["gomoku15_free_fair"], _name="gomoku15_free_fair")
    # Simulate 3-stone fair opening: B(112), W(113), B(127) -> White (-1) moves first!
    b0 = [0] * 225
    b1 = b0[:]
    b1[112] = 1
    b2 = b1[:]
    b2[113] = 2
    b3 = b2[:]
    b3[127] = 1  # state at MCTS move 0 (White to move!)
    b4 = b3[:]
    b4[128] = 2  # state at MCTS move 1 (Black to move!)
    payload = {
        "opening": [112, 113, 127],
        "pre_states": [b0, b1, b2],
        "states": [b3, b4],
        "players": [-1, 1],
        "policies": [[(128, 1.0)], [(142, 1.0)]],
        "outcome": 1.0,  # Black wins
        "trace": [{"p_flip": 0.1}, {"p_flip": 0.05}],
    }
    states, policies, outcome, traces = decode_streamed_selfplay_game(cfg, payload)
    assert traces[0]["player"] == -1
    assert traces[1]["player"] == 1
    # History plane t=1 on move 0 (White perspective: my=2, opp=1) must see pre_states[-1] = b2!
    # In b2: cell 113 (r=7,c=8) is White (my -> plane 2), cell 112 (r=7,c=7) is Black (opp -> plane 3)
    assert states[0][2, 7, 8] == 1.0
    assert states[0][3, 7, 7] == 1.0
    assert states[0][16, 0, 0] == 0.0  # White to move

    rb = ReplayBuffer(100, seed=42)
    rb.add_game(states, policies, outcome, traces=traces)
    # Move 0 is White (-1), Black won (+1) -> value MUST be -1.0 (NOT +1.0!)
    assert rb.buf[0].value == -1.0
    # Move 1 is Black (+1), Black won (+1) -> value MUST be +1.0
    assert rb.buf[1].value == 1.0


def test_replay_isolated_rng_and_d4_symmetry_equivariance():
    rb1 = ReplayBuffer(64, recent_fraction=0.5, recent_window=16, seed=123)
    rb2 = ReplayBuffer(64, recent_fraction=0.5, recent_window=16, seed=123)
    for idx in range(32):
        s = np.full((17, 7, 7), float(idx), dtype=np.float32)
        p = np.zeros(49, dtype=np.float32)
        p[idx % 49] = 1.0
        rb1.add(s, p, float(idx % 2))
        rb2.add(s, p, float(idx % 2))

    # Perturb global RNGs between rb1 and rb2 sampling -> must NOT affect rb2!
    random.seed(999999)
    np.random.seed(999999)
    b1 = list(rb1.build_dataloader(8, 3))
    for _ in range(100):
        random.random()
        np.random.rand()
    b2 = list(rb2.build_dataloader(8, 3))
    for (s1, p1, v1), (s2, p2, v2) in zip(b1, b2):
        assert np.allclose(s1.numpy(), s2.numpy())
        assert np.allclose(p1.numpy(), p2.numpy())
        assert np.allclose(v1.numpy(), v2.numpy())

    # D4 equivariance on 9x9 Go with pass_action=81 fixed
    rb_go = ReplayBuffer(
        16, seed=7, symmetry_augment=True, board_size=9, pass_action=81
    )
    s_go = np.zeros((17, 9, 9), dtype=np.float32)
    s_go[0, 1, 2] = 1.0  # single stone at (1, 2)
    p_go = np.zeros(82, dtype=np.float32)
    p_go[1 * 9 + 2] = 0.7
    p_go[81] = 0.3  # pass action
    rb_go.add(s_go, p_go, 1.0)
    ex = rb_go.buf[0]
    for sym in range(8):
        ex_t = _apply_d4_to_example(ex, sym, 9, 81)
        pos_board = np.argwhere(ex_t.state[0] > 0.5)
        assert len(pos_board) == 1
        r_t, c_t = int(pos_board[0, 0]), int(pos_board[0, 1])
        dense_p = np.zeros(82, dtype=np.float32)
        dense_p[ex_t.policy.idx] = ex_t.policy.val
        assert abs(dense_p[r_t * 9 + c_t] - 0.7) < 1e-6
        assert abs(dense_p[81] - 0.3) < 1e-6


def test_ablation_study_fair_contract_and_joint_elo(tmp_path):
    ablation = _load_ablation_module()

    # Joint BT-MLE in aggregate_matches
    runs = [
        {"id": "C1", "condition": "C1", "seed": 42},
        {"id": "C2", "condition": "C2", "seed": 42},
        {"id": "C3", "condition": "C3", "seed": 42},
    ]
    matches = [
        {
            "eval_condition": "E1",
            "a_id": "C1",
            "b_id": "C2",
            "wins_a": 30,
            "wins_b": 10,
            "draws": 0,
            "games": 40,
            "scored_games": 40,
        },
        {
            "eval_condition": "E1",
            "a_id": "C2",
            "b_id": "C3",
            "wins_a": 30,
            "wins_b": 10,
            "draws": 0,
            "games": 40,
            "scored_games": 40,
        },
        {
            "eval_condition": "E1",
            "a_id": "C1",
            "b_id": "C3",
            "wins_a": 36,
            "wins_b": 4,
            "draws": 0,
            "games": 40,
            "scored_games": 40,
        },
    ]
    agg = ablation.aggregate_matches(runs, matches)
    assert [row["id"] for row in agg["overall"]] == ["C1", "C2", "C3"]
    assert (
        agg["overall"][0]["self_contained_elo"]
        > agg["overall"][1]["self_contained_elo"]
        > agg["overall"][2]["self_contained_elo"]
    )
    assert abs(sum(r["self_contained_elo"] for r in agg["overall"])) < 0.1
    assert agg["elo_diagnostics"]["overall"]["anchor_free"] is True
    assert agg["elo_diagnostics"]["overall"]["order_invariant"] is True

    # Fair-ablation command & shared matched-init checkpoint
    args = type(
        "Args",
        (),
        {
            "game": "gomoku15_free_fair",
            "iterations": 2,
            "eval_games": 8,
            "eval_interval": 2,
            "rust_binary": "./target/release/mcts_demo",
            "backend": "torch",
            "device": "cpu",
            "games_per_iter": 4,
            "quick": False,
            "no_autotune": False,
            "resident_session": False,
            "runtime_autotune": False,
            "no_pipeline": False,
            "fair_ablation": True,
            "fair_opening": True,
            "fair_opening_style": "local_box_balanced",
            "fair_opening_book_size": 16,
        },
    )()
    ckpt1, sha1 = ablation.ensure_shared_seed_init_checkpoint(args, tmp_path, 42)
    ckpt2, sha2 = ablation.ensure_shared_seed_init_checkpoint(args, tmp_path, 42)
    assert ckpt1 is not None and ckpt1 == ckpt2 and sha1 == sha2 and len(sha1) == 64

    cmd = ablation.build_training_command(
        args,
        {"search_profile": "quartz", "vl_mode": "adaptive"},
        42,
        tmp_path / "run_a",
        init_checkpoint=ckpt1,
    )
    assert "--retune" not in cmd
    assert "--fair-ablation" in cmd
    assert "--no-autotune" in cmd
    assert "--no-pipeline" in cmd
    assert "--init-checkpoint" in cmd
    assert "--fair-opening" in cmd

    # Opening book for gomoku15_free_fair is non-empty and D4-unique
    book = ablation.build_opening_book("gomoku15_free_fair", args=args, eval_seed=42)
    assert len(book) >= 16
    assert all(len(seq) >= 3 for seq in book)


def test_rust_search_options_forwards_fair_opening():
    opts = rust_search_options(
        {
            "fair_opening": True,
            "fair_opening_style": "pro",
            "fair_opening_min_plies": 3,
            "fair_opening_max_plies": 3,
            "fair_opening_balance_window": 0.12,
        }
    )
    assert opts["fair_opening"] is True
    assert opts["fair_opening_style"] == "pro"
    assert opts["fair_opening_min_plies"] == 3
    assert opts["fair_opening_max_plies"] == 3
    assert opts["fair_opening_balance_window"] == 0.12


def test_renju_promotion_immediate_five_other_dir_parity():
    N = 15
    g = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
    # Row 9 open three + Col 7 gap-three whose unique Straight-Four promotion q=(7,7)
    # completes an immediate exact 5 on the main diagonal (5,5)-(6,6)-(7,7)-(8,8)-(9,9).
    for r, c in ((9, 8), (9, 9), (6, 7), (8, 7), (5, 5), (6, 6), (8, 8)):
        g._board[r * N + c] = 1
    g._player = 1
    assert not g.is_forbidden(9 * N + 7)


def test_rapfi_yxshowforbid_dense_board_parity():
    rapfi_bin = Path(
        "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime/rapfi_search/pbrain-rapfi-linux-clang-avx2"
    )
    if not rapfi_bin.exists():
        pytest.skip("external Rapfi binary not present")

    N = 15
    boards: list[tuple[str, list[int]]] = []

    def _pad_whites_equal_blacks(board: list[int]) -> list[int]:
        blacks = sum(1 for v in board if v == 1)
        whites = sum(1 for v in board if v == -1)
        # Place harmless White stones along row 0/14 corners so n_black == n_white
        # (YXBOARD requires strictly alternating B/W move history with Black to move).
        pad_cells = [
            0 * N + 0,
            0 * N + 2,
            0 * N + 4,
            0 * N + 6,
            0 * N + 8,
            0 * N + 10,
            0 * N + 12,
            0 * N + 14,
            14 * N + 0,
            14 * N + 2,
            14 * N + 4,
            14 * N + 6,
            14 * N + 8,
            14 * N + 10,
            14 * N + 12,
            14 * N + 14,
        ]
        for p in pad_cells:
            if whites >= blacks:
                break
            if board[p] == 0:
                board[p] = -1
                whites += 1
        assert blacks == whites
        return board

    # 1. Dead three
    b = [0] * 225
    b[7 * N + 3] = -1
    for r, c in ((7, 4), (7, 5), (5, 6), (6, 6)):
        b[r * N + c] = 1
    boards.append(("dead_three", _pad_whites_equal_blacks(b)))

    # 2. Off-by-5 overline trap
    b = [0] * 225
    for c in (2, 4, 5, 6):
        b[7 * N + c] = 1
    b[7 * N + 8] = -1
    for r in (4, 5, 6):
        b[r * N + 7] = 1
    boards.append(("overline_trap", _pad_whites_equal_blacks(b)))

    # 3. Single-line double-four
    b = [0] * 225
    for c in (3, 5, 6, 9):
        b[7 * N + c] = 1
    boards.append(("single_line_44", _pad_whites_equal_blacks(b)))

    # 4. RIF 9.3 recursive false-three
    b = [0] * 225
    for r, c in ((6, 7), (8, 7), (7, 5), (7, 8), (4, 6), (5, 6), (8, 6)):
        b[r * N + c] = 1
    boards.append(("rif93_false_three", _pad_whites_equal_blacks(b)))

    # 5. RIF 9.3 promotion square immediate 5-in-a-row in another direction (A_FIVE)
    b = [0] * 225
    for r, c in ((9, 8), (9, 9), (6, 7), (8, 7), (5, 5), (6, 6), (8, 8)):
        b[r * N + c] = 1
    boards.append(("rif93_promo_immediate_five", _pad_whites_equal_blacks(b)))

    # 6. 200 dense seeded random boards (9x9 center) + 100 ultra-dense boards (7x7 center)
    rng = random.Random(20261213)
    center9 = [r * N + c for r in range(3, 12) for c in range(3, 12)]
    center7 = [r * N + c for r in range(4, 11) for c in range(4, 11)]
    for batch_tag, pool, lo, hi, count in (
        ("rand_dense", center9, 12, 20, 200),
        ("rand_ultradense", center7, 11, 17, 100),
    ):
        for idx in range(count):
            b = [0] * 225
            n_each = rng.randint(lo, hi)
            chosen = rng.sample(pool, 2 * n_each)
            for p in chosen[:n_each]:
                b[p] = 1
            for p in chosen[n_each:]:
                b[p] = -1
            # Exclude positions already containing a 5-in-a-row
            has_five = False
            for r in range(N):
                for c in range(N):
                    v = b[r * N + c]
                    if v == 0:
                        continue
                    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                        cnt = 1
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < N and 0 <= nc < N and b[nr * N + nc] == v:
                            cnt += 1
                            nr += dr
                            nc += dc
                        if (v == 1 and cnt == 5) or (v == -1 and cnt >= 5):
                            has_five = True
                            break
                    if has_five:
                        break
                if has_five:
                    break
            if not has_five:
                boards.append((f"{batch_tag}_{idx}", b))

    proc = subprocess.Popen(
        [str(rapfi_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write("START 15\nINFO rule 4\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Rapfi terminated before OK")
            if line.strip().startswith("OK"):
                break

        total_empty = 0
        total_forbids = 0
        mismatches = []
        for name, b in boards:
            blacks = [(pos % N, pos // N) for pos, v in enumerate(b) if v == 1]
            whites = [(pos % N, pos // N) for pos, v in enumerate(b) if v == -1]
            assert len(blacks) == len(whites)
            lines = ["YXBOARD"]
            for (bx, by), (wx, wy) in zip(blacks, whites):
                lines.append(f"{bx},{by},1")
                lines.append(f"{wx},{wy},2")
            lines.append("DONE")
            lines.append("YXSHOWFORBID")
            proc.stdin.write("\n".join(lines) + "\n")
            proc.stdin.flush()

            rapfi_forbids: set[int] = set()
            while True:
                out = proc.stdout.readline()
                if not out:
                    raise RuntimeError(f"Rapfi EOF on board {name}")
                s = out.strip()
                if s.startswith("FORBID"):
                    payload = s[len("FORBID") :].strip().rstrip(".")
                    if payload:
                        for i in range(0, len(payload), 4):
                            chunk = payload[i : i + 4]
                            if len(chunk) == 4:
                                col = int(chunk[0:2], 10)
                                row = int(chunk[2:4], 10)
                                rapfi_forbids.add(row * N + col)
                    break

            total_forbids += len(rapfi_forbids)
            g = GomokuGameAdapter(15, 5, variant="gomoku15_renju")
            g._board = list(b)
            g._player = 1
            for pos in range(N * N):
                if b[pos] != 0:
                    continue
                total_empty += 1
                ours = g.is_forbidden(pos)
                theirs = pos in rapfi_forbids
                if ours != theirs:
                    mismatches.append((name, divmod(pos, N), ours, theirs))
        assert mismatches == [], f"Rapfi YXSHOWFORBID mismatches: {mismatches[:5]}"
        assert total_empty >= 40000
        assert total_forbids >= 200, (
            f"sanity check: expected >=200 forbidden cells, got {total_forbids}"
        )
    finally:
        try:
            proc.stdin.write("END\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.terminate()
        proc.wait(timeout=5)


def test_load_epoch_history_and_plots_ignore_fair_ablation_manifest(tmp_path):
    from quartz.train_loop import generate_training_plots, load_epoch_history

    log_path = tmp_path / "train_log.jsonl"
    rows = [
        {"_type": "fair_ablation_manifest", "seed": 42, "fair_opening": True},
        {"iter": 1, "loss": 2.0, "p_loss": 1.5, "v_loss": 0.5},
        {"_type": "eval", "iter": 2, "verdict": "reject"},
        {
            "iter": 2,
            "loss": 1.8,
            "p_loss": 1.3,
            "v_loss": 0.5,
            "published_elo": 12.0,
            "champion_elo": 0.0,
            "elo_gap": 12.0,
            "score_rate": 0.55,
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    history = load_epoch_history(str(log_path))
    assert len(history) == 2
    assert [h["iter"] for h in history] == [1, 2]
    assert generate_training_plots(str(log_path), str(tmp_path)) is True
    assert (tmp_path / "training_loss.png").is_file()
