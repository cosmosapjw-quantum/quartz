"""Origin174 C05/C07 training split, leakage, symmetry legality, and seed alignment tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.quartz174.split import (  # noqa: E402
    GAME_SYMMETRY_GROUP,
    check_seed_alignment_v174,
    symmetry_orbit_key_v174,
    validate_rows_strict_v174,
    verify_split_no_leakage,
)


def _make_row(
    lane: str,
    rows: int,
    cols: int,
    ch: int,
    n_act: int,
    *,
    grid=None,
    player=1,
    finished=True,
    z=1.0,
    game_id=0,
    src="arm",
):
    if grid is None:
        g = np.zeros((ch, rows, cols), dtype=np.float32)
        g[0, 0, 1] = 1.0
    else:
        g = np.asarray(grid, dtype=np.float32)
    return {
        "lane": lane,
        "player": player,
        "ply": 2,
        "planes": g.reshape(-1).tolist(),
        "legal": [0, 1, min(2, n_act - 1)],
        "pi": [0.5, 0.3, 0.2],
        "finished": finished,
        "z": z if finished else 0.0,
        "game_id": game_id,
        "_source_tag": src,
    }


def test_c05_game_legal_symmetry_groups_reject_illegal_rotations():
    # Chess: rotating or flipping board MUST NOT collapse to same orbit key (identity only!)
    g_chess = np.zeros((18, 8, 8), dtype=np.float32)
    g_chess[0, 1, 0] = 1.0  # a2 pawn
    g_chess_rot = np.rot90(g_chess, 1, axes=(1, 2))
    g_chess_hflip = g_chess[:, :, ::-1]
    r0 = _make_row("chess", 8, 8, 18, 4672, grid=g_chess, game_id=1, src="tr")
    r_rot = _make_row("chess", 8, 8, 18, 4672, grid=g_chess_rot, game_id=2, src="ev")
    r_flip = _make_row("chess", 8, 8, 18, 4672, grid=g_chess_hflip, game_id=3, src="ev")
    assert GAME_SYMMETRY_GROUP["chess"] == ("identity_only", 1)
    assert symmetry_orbit_key_v174("chess", r0) != symmetry_orbit_key_v174(
        "chess", r_rot
    )
    assert symmetry_orbit_key_v174("chess", r0) != symmetry_orbit_key_v174(
        "chess", r_flip
    )

    # Connect4: horizontal mirror collapses, vertical mirror MUST NOT collapse!
    g_c4 = np.zeros((3, 6, 7), dtype=np.float32)
    g_c4[0, 5, 0] = 1.0  # bottom-left disc
    g_c4_hflip = g_c4[:, :, ::-1]
    g_c4_vflip = g_c4[:, ::-1, :]
    c0 = _make_row("gravity_connect4", 6, 7, 3, 7, grid=g_c4, game_id=1, src="tr")
    c_h = _make_row(
        "gravity_connect4", 6, 7, 3, 7, grid=g_c4_hflip, game_id=2, src="ev"
    )
    c_v = _make_row(
        "gravity_connect4", 6, 7, 3, 7, grid=g_c4_vflip, game_id=3, src="ev"
    )
    assert symmetry_orbit_key_v174("gravity_connect4", c0) == symmetry_orbit_key_v174(
        "gravity_connect4", c_h
    )
    assert symmetry_orbit_key_v174("gravity_connect4", c0) != symmetry_orbit_key_v174(
        "gravity_connect4", c_v
    )

    # Hex5: 180-deg rotation collapses, 90-deg rotation MUST NOT collapse!
    g_hx = np.zeros((3, 5, 5), dtype=np.float32)
    g_hx[0, 0, 1] = 1.0
    g_hx_180 = np.rot90(g_hx, 2, axes=(1, 2))
    g_hx_90 = np.rot90(g_hx, 1, axes=(1, 2))
    h0 = _make_row("hex5", 5, 5, 3, 25, grid=g_hx, game_id=1, src="tr")
    h180 = _make_row("hex5", 5, 5, 3, 25, grid=g_hx_180, game_id=2, src="ev")
    h90 = _make_row("hex5", 5, 5, 3, 25, grid=g_hx_90, game_id=3, src="ev")
    assert symmetry_orbit_key_v174("hex5", h0) == symmetry_orbit_key_v174("hex5", h180)
    assert symmetry_orbit_key_v174("hex5", h0) != symmetry_orbit_key_v174("hex5", h90)


def test_c05_negative_leakage_and_mask_rejections():
    g_tr = np.zeros((3, 3, 3), dtype=np.float32)
    g_tr[0, 0, 1] = 1.0
    g_ev_clean = np.zeros((3, 3, 3), dtype=np.float32)
    g_ev_clean[0, 1, 1] = 1.0  # center square is distinct D4 orbit from edge square!

    tr = [_make_row("tictactoe", 3, 3, 3, 9, grid=g_tr, game_id=1, src="train_p1")]
    ev_clean = [
        _make_row("tictactoe", 3, 3, 3, 9, grid=g_ev_clean, game_id=101, src="eval_p1")
    ]
    out = verify_split_no_leakage("tictactoe", tr, ev_clean)
    assert out["zero_leakage_verified"] is True

    # 1. Exact duplicate rejected
    ev_dup = [copy.deepcopy(tr[0])]
    ev_dup[0]["_source_tag"] = "eval_p1"
    ev_dup[0]["game_id"] = 202
    with pytest.raises(ValueError, match="exact_duplicate_leakage"):
        verify_split_no_leakage("tictactoe", tr, ev_dup)

    # 2. D4 symmetric twin rejected
    g_rot90 = np.rot90(g_tr, 1, axes=(1, 2))
    ev_sym = [
        _make_row("tictactoe", 3, 3, 3, 9, grid=g_rot90, game_id=203, src="eval_p1")
    ]
    with pytest.raises(ValueError, match="symmetry_orbit_leakage"):
        verify_split_no_leakage("tictactoe", tr, ev_sym)

    # 3. Gen0 cross-generation overlap rejected
    g0 = [_make_row("tictactoe", 3, 3, 3, 9, grid=g_ev_clean, game_id=5, src="gen0")]
    with pytest.raises(ValueError, match="exact_duplicate_leakage"):
        verify_split_no_leakage("tictactoe", tr, ev_clean, gen0_rows=g0)

    # 4. Empty terminal mask rejected
    ev_no_term = [
        _make_row(
            "tictactoe",
            3,
            3,
            3,
            9,
            grid=g_ev_clean,
            finished=False,
            z=0.0,
            game_id=204,
            src="eval_p1",
        )
    ]
    with pytest.raises(ValueError, match="empty_terminal_mask"):
        validate_rows_strict_v174(
            "tictactoe", ev_no_term, require_nonempty_terminal=True
        )

    # 5. Non-terminal nonzero label leakage rejected
    ev_leak_z = copy.deepcopy(ev_no_term)
    ev_leak_z[0]["z"] = 1.0
    with pytest.raises(ValueError, match="label_leakage_nonterminal_nonzero_z"):
        validate_rows_strict_v174(
            "tictactoe", ev_leak_z, require_nonempty_terminal=False
        )

    # 6. Seed mismatch and train/eval seed collision rejected
    with pytest.raises(ValueError, match="seed_mismatch"):
        check_seed_alignment_v174(
            {"fixed": 100, "quartz": 200}, {"fixed": 100, "quartz": 201}, {999}
        )
    with pytest.raises(ValueError, match="seed_collision_train_eval"):
        check_seed_alignment_v174(
            {"fixed": 100, "quartz": 200}, {"fixed": 100, "quartz": 200}, {200}
        )
