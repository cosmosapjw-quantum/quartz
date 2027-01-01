"""Origin174 C08 arena estimands, censoring separation, evaluator-mismatch, and broken-pair tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.quartz174.arena import compute_manski_and_hoeffding  # noqa: E402


def _mk_pair(
    lane: str,
    pid: int,
    st0: str,
    st1: str,
    *,
    ea="sha_same",
    eb="sha_same",
    p0=1,
    p1=-1,
):
    return {
        "lane": lane,
        "pair_id": pid,
        "opening_hash": f"{lane}_{pid}",
        "open_plies": 2,
        "arm_a_eval_sha256": ea,
        "arm_b_eval_sha256": eb,
        "games": [
            {"swap": False, "a_player": p0, "status": st0, "plies": 10},
            {"swap": True, "a_player": p1, "status": st1, "plies": 10},
        ],
    }


def test_c08_manski_bounds_and_censored_separation():
    # All-censored lane must yield exact [0.0, 1.0] bounds and be flagged in zero_terminal_lanes!
    recs = [_mk_pair("go9_cn", i, "cap", "cap") for i in range(4)]
    out = compute_manski_and_hoeffding(recs, n_boot=500, boot_seed=174)
    assert out["total_D"] == 0 and out["total_C_cap"] == 8
    assert out["macro_bound_L"] == 0.0 and out["macro_bound_U"] == 1.0
    assert out["all_lanes_have_terminal"] is False
    assert out["zero_terminal_lanes"] == ["go9_cn"]

    # Mixed terminal + censored: W=4, D=1, L=1, C=2 -> N=8, L=(4+0.5)/8=0.5625, U=L+2/8=0.8125
    recs2 = [
        _mk_pair("chess", 0, "win", "win"),
        _mk_pair("chess", 1, "win", "win"),
        _mk_pair("chess", 2, "draw", "loss"),
        _mk_pair("chess", 3, "cap", "cap"),
    ]
    out2 = compute_manski_and_hoeffding(recs2, n_boot=500, boot_seed=174)
    assert (
        out2["total_W"] == 4
        and out2["total_D"] == 1
        and out2["total_L"] == 1
        and out2["total_C_cap"] == 2
    )
    assert abs(out2["macro_bound_L"] - 0.5625) < 1e-12
    assert abs(out2["macro_bound_U"] - 0.8125) < 1e-12
    assert out2["all_lanes_have_terminal"] is True


def test_c08_negative_evaluator_mismatch_and_broken_pair_rejection():
    with pytest.raises(ValueError, match="evaluator_mismatch"):
        compute_manski_and_hoeffding(
            [_mk_pair("chess", 0, "win", "win", ea="aaa", eb="bbb")], n_boot=100
        )

    bad_pair = _mk_pair("chess", 0, "win", "win")
    bad_pair["games"] = bad_pair["games"][:1]
    with pytest.raises(ValueError, match="broken_pair"):
        compute_manski_and_hoeffding([bad_pair], n_boot=100)

    bad_swap = _mk_pair("chess", 0, "win", "win", p0=1, p1=1)
    with pytest.raises(ValueError, match="broken_color_swap"):
        compute_manski_and_hoeffding([bad_swap], n_boot=100)
