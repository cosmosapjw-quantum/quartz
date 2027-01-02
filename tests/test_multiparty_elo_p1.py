"""Comprehensive tests for P1 zero-hyperparameter multi-party Elo & promotion."""

from __future__ import annotations

import hashlib
import json
import math
import pytest

from quartz import evaluation, multiparty_elo as mpe


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _pair(opening: str, a: str, b: str, s_a_first: float, s_b_first: float, *, game: str = "chess", proto: str = "p1"):
    return [
        dict(game=game, protocol=proto, opening=opening, first=a, second=b, score_first=s_a_first),
        dict(game=game, protocol=proto, opening=opening, first=b, second=a, score_first=s_b_first),
    ]


def test_zero_hyperparameters_and_no_k_factor_accepted():
    rows = _pair("op1", "A", "B", 1, 0) + _pair("op2", "A", "B", 0, 1)
    rep = mpe.fit_multiparty_elo(rows, game="chess", protocol="p1")
    assert rep["tunable_hyperparameters"] == dict(
        k_factor=None,
        edge_prior=0.0,
        ridge=0.0,
        draw_parameter=None,
        arbitrary_anchor_weights=False,
    )
    assert rep["human_elo"] is None
    with pytest.raises(TypeError):
        mpe.fit_multiparty_elo(rows, game="chess", protocol="p1", k_factor=32)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        mpe.fit_multiparty_elo(rows, game="chess", protocol="p1", edge_prior=0.5)  # type: ignore[call-arg]


def test_order_invariance_and_exact_bt_mle_residual():
    rows = []
    # A vs B: 3 wins, 1 loss (75% -> +190.85 Elo)
    for i in range(3):
        rows.extend(_pair(f"ab{i}", "A", "B", 1, 0))
    rows.extend(_pair("ab3", "A", "B", 0, 1))
    # B vs C: 3 wins, 1 loss (75% -> +190.85 Elo)
    for i in range(3):
        rows.extend(_pair(f"bc{i}", "B", "C", 1, 0))
    rows.extend(_pair("bc3", "B", "C", 0, 1))
    # A vs C: 9 wins, 1 loss (90% -> +381.70 Elo, exactly transitive!)
    for i in range(9):
        rows.extend(_pair(f"ac{i}", "A", "C", 1, 0))
    rows.extend(_pair("ac9", "A", "C", 0, 1))

    r1 = mpe.fit_multiparty_elo(
        rows,
        game="chess",
        protocol="p1",
        roles={"A": "incumbent", "B": "intermediate", "C": "initial"},
        anchors={"C": 0.0},
    )
    r2 = mpe.fit_multiparty_elo(
        list(reversed(rows)),
        game="chess",
        protocol="p1",
        roles={"A": "incumbent", "B": "intermediate", "C": "initial"},
        anchors={"C": 0.0},
    )
    assert r1["component_count"] == 1
    assert r1["scc_count"] == 1
    assert r1["separated_edge_count"] == 0
    assert math.isclose(r1["players"]["C"]["elo"], 0.0, abs_tol=1e-10)
    expected_b = 400.0 * math.log10(3.0)
    assert math.isclose(r1["players"]["B"]["elo"], expected_b, abs_tol=1e-4)
    assert math.isclose(r1["players"]["A"]["elo"], 2.0 * expected_b, abs_tol=1e-4)
    for p in ("A", "B", "C"):
        assert math.isclose(r1["players"][p]["elo"], r2["players"][p]["elo"], abs_tol=1e-10)
    assert r1["sccs"][0]["max_triad_elo_curl"] < 1e-6
    assert r1["sccs"][0]["hodge_cycle_energy_fraction"] < 1e-12


def test_complete_separation_and_graph_disconnection():
    rows = []
    # Island 1: X sweeps Y 8-0 (complete separation -> SCC cut, NO fake finite gap!)
    for i in range(4):
        rows.extend(_pair(f"xy{i}", "X", "Y", 1, 0))
    # Island 2: P and Q split 50-50 (disconnected from X, Y)
    rows.extend(_pair("pq0", "P", "Q", 1, 0))
    rows.extend(_pair("pq1", "P", "Q", 0, 1))

    rep = mpe.fit_multiparty_elo(rows, game="chess", protocol="p1", anchors={"P": 100.0})
    assert rep["component_count"] == 2
    assert rep["separated_edge_count"] == 1
    sep = rep["separated_edges"][0]
    assert sep["winner"] == "X"
    assert sep["lower_score_u"] > 0.5 or sep["upper_score_u"] == 1.0
    assert rep["edges"][1]["fitted_delta_elo"] is None or sep["u"] == "X"
    pfn = rep["_pairwise_fn"]
    assert pfn("X", "P")["comparable"] is False
    assert pfn("X", "P")["reason"] == "disconnected_components"
    assert pfn("X", "Y")["comparable"] is False
    assert pfn("X", "Y")["reason"] == "complete_separation_scc_cut"
    assert pfn("P", "Q")["comparable"] is True


def test_anchor_uncertainty_propagation_and_exact_two_anchor_nullspace():
    rows = []
    for i in range(3):
        rows.extend(_pair(f"a1_{i}", "A1", "A2", 1, 0))
    rows.extend(_pair("a1_3", "A1", "A2", 0, 1))
    # Unbiased anchors with variance 400.0 each
    r_unc = mpe.fit_multiparty_elo(
        rows,
        game="chess",
        protocol="p1",
        anchors={"A1": 1400.0, "A2": 1200.0},
        anchor_cov={"A1": 400.0, "A2": 400.0},
        anchor_scale="external_calibrated",
    )
    r_exact = mpe.fit_multiparty_elo(
        rows,
        game="chess",
        protocol="p1",
        anchors={"A1": 1400.0, "A2": 1200.0},
        anchor_scale="external_calibrated",
    )
    assert r_unc["players"]["A1"]["se"] > r_exact["players"]["A1"]["se"]
    assert r_unc["sccs"][0]["anchor_chi2"] is not None
    assert r_unc["sccs"][0]["anchor_df"] == 1
    assert r_exact["sccs"][0]["anchor_chi2"] is not None
    assert r_unc["scales"]["human_elo"] is None


def test_intransitivity_curl_and_hodge_energy():
    # Rock-paper-scissors cycle: A beats B (75%), B beats C (75%), C beats A (75%)
    rows = []
    for u, v in [("A", "B"), ("B", "C"), ("C", "A")]:
        for i in range(3):
            rows.extend(_pair(f"{u}{v}{i}", u, v, 1, 0))
        rows.extend(_pair(f"{u}{v}3", u, v, 0, 1))
    rep = mpe.fit_multiparty_elo(rows, game="chess", protocol="p1")
    scc = rep["sccs"][0]
    assert scc["interior_triad_count"] == 1
    assert scc["max_triad_elo_curl"] > 500.0
    assert scc["hodge_cycle_energy_fraction"] > 0.99
    assert scc["deviance_g2"] > 1.0


def test_missing_half_pair_and_duplicate_rejected():
    bad = [dict(game="chess", protocol="p1", opening="op1", first="A", second="B", score_first=1)]
    with pytest.raises(ValueError, match="missing color-swapped seat"):
        mpe.fit_multiparty_elo(bad, game="chess", protocol="p1")
    dup = _pair("op1", "A", "B", 1, 0) + [dict(game="chess", protocol="p1", opening="op1", first="A", second="B", score_first=0)]
    with pytest.raises(ValueError, match="duplicate"):
        mpe.fit_multiparty_elo(dup, game="chess", protocol="p1")


def test_sequential_promotion_promotes_strong_and_blocks_cycling():
    proto = _sha("proto-v1")
    rnd, g0, inc = _sha("random"), _sha("initial"), _sha("incumbent")
    c_good, c_cycle = _sha("good"), _sha("cycler")
    anchors = {"random": rnd, "initial": g0, "incumbent": inc}

    # Attempt 1: c_good sweeps incumbent, random, initial across 32 openings -> promotes!
    ops1 = [_sha(f"op1-{i}") for i in range(32)]
    rows1 = []
    for op in ops1:
        rows1.extend(_pair(op, c_good, inc, 1, 0, proto=proto))
        rows1.extend(_pair(op, c_good, rnd, 1, 0, proto=proto))
        rows1.extend(_pair(op, c_good, g0, 1, 0, proto=proto))
        rows1.extend(_pair(op, inc, rnd, 0, 1, proto=proto))
        rows1.extend(_pair(op, inc, g0, 0, 1, proto=proto))
    res1 = evaluation.evaluate_multiparty(
        campaign=True,
        game="chess",
        protocol=proto,
        fixed_anchors=anchors,
        attempts=[dict(checkpoint=1, candidate=c_good, openings=ops1, rows=rows1)],
    )
    assert res1["attempts"][0]["promote"] is True
    assert res1["first_promotion"]["candidate"] == c_good
    assert res1["human_elo"] is None

    # Attempt 2 (cycling): c_cycle beats inc 100% but loses 0% to rnd & g0 while inc beats rnd & g0 100%
    ops2 = [_sha(f"op2-{i}") for i in range(32)]
    rows2 = []
    for op in ops2:
        rows2.extend(_pair(op, c_cycle, inc, 1, 0, proto=proto))
        rows2.extend(_pair(op, c_cycle, rnd, 0, 1, proto=proto))
        rows2.extend(_pair(op, c_cycle, g0, 0, 1, proto=proto))
        rows2.extend(_pair(op, inc, rnd, 1, 0, proto=proto))
        rows2.extend(_pair(op, inc, g0, 1, 0, proto=proto))
    res2 = mpe.sequential_promotion_campaign(
        [dict(checkpoint=1, candidate=c_cycle, openings=ops2, rows=rows2)],
        game="chess",
        protocol=proto,
        fixed_anchors=anchors,
    )
    assert res2["attempts"][0]["direct_lower_score"] > 0.5
    assert res2["attempts"][0]["anti_cycling_guard_passed"] is False
    assert res2["attempts"][0]["promote"] is False


def test_paired_variance_distinguishes_draws_from_splits():
    # Case 1: all draws (100% 0.5-0.5 -> paired sandwich var = 0)
    rows_draw = [_r for i in range(10) for _r in _pair(f"d{i}", "A", "B", 0.5, 0.5)]
    # Case 2: first-player always wins (1, 1) -> cancels within each pair (var = 0)
    rows_color_cancel = [_r for i in range(10) for _r in _pair(f"c{i}", "A", "B", 1, 1)]
    # Case 3: alternating A-sweeps (1, 0 -> y=2) and B-sweeps (0, 1 -> y=0) across openings
    rows_split = []
    for i in range(10):
        if i % 2 == 0:
            rows_split.extend(_pair(f"s{i}", "A", "B", 1, 0))
        else:
            rows_split.extend(_pair(f"s{i}", "A", "B", 0, 1))
    rd = mpe.fit_multiparty_elo(rows_draw, game="chess", protocol="p1")
    rc = mpe.fit_multiparty_elo(rows_color_cancel, game="chess", protocol="p1")
    rs = mpe.fit_multiparty_elo(rows_split, game="chess", protocol="p1")
    assert rd["players"]["A"]["se_paired_sandwich"] == 0.0
    assert rc["players"]["A"]["se_paired_sandwich"] == 0.0
    assert rs["players"]["A"]["se_paired_sandwich"] > 0.0


def test_partially_anchored_scale_and_bool_anchor_cov_rejected():
    # SCC 0: A vs B split across 2 pairs
    rows = _pair("ab0", "A", "B", 1, 0) + _pair("ab1", "A", "B", 0, 1)
    # Separated external anchor S beats A 2-0 (1 pair -> sandwich SE None; SCC 0 remains unanchored!)
    rows.extend(_pair("sa0", "S", "A", 1, 0))
    rep = mpe.evaluate_multiparty(
        rows=rows,
        game="chess",
        protocol="p1",
        roles={"A": "intermediate", "B": "intermediate", "S": "external_anchor"},
        anchors={"S": 1249.92},
        anchor_cov={"S": 49.36 ** 2},
        anchor_scale="external_calibrated",
    )
    assert rep["scale_type"] == "partially_anchored"
    assert rep["requested_scale_type"] == "external_calibrated"
    assert rep["scales"]["partially_anchored"] is True
    assert rep["scales"]["external_calibrated_elo"] is False
    assert rep["players"]["A"]["scale_type"] == "internal_panel"
    assert rep["players"]["S"]["scale_type"] == "external_calibrated"
    assert rep["players"]["S"]["se_paired_sandwich"] is None
    assert rep["all_sccs_converged"] is True

    with pytest.raises(ValueError, match="booleans"):
        mpe.evaluate_multiparty(
            rows=rows,
            game="chess",
            protocol="p1",
            anchors={"S": 1249.92},
            anchor_cov=[[True]],
            anchor_order=["S"],
            anchor_scale="external_calibrated",
        )
