"""Unit tests for A9 modules: lineage resolver, SF1000 power/EMT/diluted rungs, and clock launcher."""

from __future__ import annotations

import json
import shutil

import pytest

from quartz import chess_stockfish as csf
from tools.v13 import a7_clock, a9_cycle, a9_sources


def test_stockfish_power_summary_and_emt_comments():
    p16 = csf.power_summary(16, attempt=1)
    assert p16["sufficient_cutoff_power"] is False
    assert p16["can_certify_below_on_sweep_loss"] is False
    assert p16["min_passing_score_tight"] is not None
    assert p16["min_passing_score_tight"] > csf.target_score(1000, 1320)

    p64 = csf.power_summary(64, attempt=1)
    assert p64["sufficient_cutoff_power"] is True
    assert p64["can_certify_below_on_sweep_loss"] is True
    assert p64["min_cutoff_pairs"] == csf.MIN_CUTOFF_PAIRS == 64

    assert csf.format_emt_comment(0) == "{[%emt 0:00:00.000]}"
    assert csf.format_emt_comment(12_345_000_000) == "{[%emt 0:00:12.345]}"
    assert csf.format_emt_comment(3_723_004_000_000) == "{[%emt 1:02:03.004]}"
    assert csf._parse_emt_ms("{[%emt 1:02:03.004]}") == 3_723_004
    assert csf._parse_emt_ms("{not emt}") is None


def test_stockfish_game_accepts_emt_and_rejects_arbitrary_comments():
    spec = dict(
        game="chess",
        pool=csf.TARGET_POOL,
        target=1000,
        anchor_uci_elo=1320,
        stockfish_sha256="a" * 64,
        uci_options=dict(Threads=1, Hash=16, UCI_LimitStrength=True, UCI_Elo=1320),
        rules=csf.RULES,
        clock="v4blk+sf8ms",
        sampling="unit-test",
    )
    unit = dict(
        unit_id="u0",
        moves=["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"],
    )
    cand = "b" * 64
    opp = csf.opponent_id(spec)
    headers = "\n".join(
        [
            '[Event "Quartz stockfish"]',
            '[Site "Local"]',
            '[Date "2027.01.02"]',
            '[Round "1"]',
            f'[White "{cand}"]',
            f'[Black "{opp}"]',
            '[Result "1-0"]',
            '[TimeControl "v4blk+sf8ms"]',
            '[Termination "normal"]',
        ]
    )
    # Mate-in-2 continuation after 8-ply Ruy Lopez isn't legal; use Fool's mate 8-ply?
    # Build valid 8-ply + checkmate game:
    unit2 = dict(
        unit_id="u1",
        moves=["f2f3", "e7e6", "g2g4", "b8c6", "a2a3", "b7b6", "a3a4", "a7a6"],
    )
    good_pgn = (
        headers
        + "\n\n1. f3 e6 2. g4 Nc6 3. a3 b6 4. a4 a6 5. b3 {[%emt 0:00:00.008]} Qh4# {[%emt 0:00:00.005]} 0-1\n"
    ).replace('[Result "1-0"]', '[Result "0-1"]')
    res = csf._game(good_pgn, 1, cand, unit2, spec, 1)
    assert res["emt_checked"] is True
    assert res["max_candidate_emt_ms"] == 8

    bad_comment = good_pgn.replace("{[%emt 0:00:00.008]}", "{bogus comment}")
    with pytest.raises(ValueError, match="comment"):
        csf._game(bad_comment, 1, cand, unit2, spec, 1)

    missing_emt = good_pgn.replace(" {[%emt 0:00:00.005]}", "")
    with pytest.raises(ValueError, match="missing emt"):
        csf._game(missing_emt, 1, cand, unit2, spec, 1)


def test_diluted_stockfish_opponent_is_deterministic():
    import chess

    class FakeSF:
        def play(self, board, limit, game=None):
            class _Res:
                move = sorted(board.legal_moves, key=lambda m: m.uci())[-1]

            return _Res()

    bd = chess.Board()
    d1 = csf.DilutedStockfishOpponent(FakeSF(), eps=0.55, seed=42)
    d2 = csf.DilutedStockfishOpponent(FakeSF(), eps=0.55, seed=42)
    assert d1.play(bd, opening_hash="abc", seat=1) == d2.play(bd, opening_hash="abc", seat=1)


def test_a9_lineage_fails_closed_on_live_tamper(tmp_path, monkeypatch):
    live = tmp_path / "src/dummy.rs"
    live.parent.mkdir(parents=True)
    live.write_bytes(b"clean")
    lineage_file = tmp_path / "source_lineage.json"
    sha = a9_sources._sha256_bytes(b"clean")
    lineage_file.write_text(
        json.dumps(
            {
                "schema": "quartz-a9-source-lineage-v1",
                "commits": a9_sources.COMMITS,
                "files": {
                    "src/dummy.rs": {
                        "alpha2": None,
                        "alpha6": None,
                        "alpha7": None,
                        "alpha8": "0" * 64,
                        "current": sha,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(a9_sources, "ROOT", tmp_path)
    monkeypatch.setattr(a9_sources, "LINEAGE_PATH", lineage_file)
    a9_sources._check_real(live, sha, "live")
    live.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="drift"):
        a9_sources._check_real(live, sha, "live")


def test_a9_permit_enforces_min_cutoff_pairs(monkeypatch):
    # Ensure permit refuses cutoff on an underpowered 16-pair report.
    fake_report = dict(
        spec=dict(target=1000, stockfish_sha256="a" * 64),
        sf_1000=True,
        pairs=16,
    )
    called = {}

    def fake_audit(*args, **kwargs):
        called["require_cutoff_power"] = kwargs.get("require_cutoff_power")
        raise ValueError("insufficient cutoff power: 16 < 64 pairs")

    monkeypatch.setattr(csf, "audit", fake_audit)
    with pytest.raises(ValueError, match="insufficient cutoff power"):
        a9_cycle.permit(True, "b" * 64, [], ({}, [], "c" * 64, "d" * 64))
    assert called["require_cutoff_power"] is True


def test_a7_clock_mock_records_launcher():
    out = a7_clock.run(gpu=False)
    assert out["launcher"] == "mock"
    assert len(out["rows"]) == 8


def test_calibrated_stockfish19_target_score_and_audit():
    import math

    p_nom = csf.target_score(1000, 1320)
    p_eff = csf.calibrated_target_score(1000, 1120.0)
    assert p_eff > p_nom
    assert math.isclose(csf.calibrated_sf_elo_from_score(p_eff, 1120.0), 1000.0, abs_tol=1e-12)
    assert csf.calibrated_sf_elo_from_score(0.0, 1120.0) is None
    assert csf.calibrated_sf_elo_from_score(1.0, 1120.0) is None

    pw = csf.power_summary(64, attempt=1, target=1000, anchor_uci_elo=1320, effective_anchor_elo=1120.0)
    assert pw["effective_anchor_elo"] == 1120.0
    assert math.isclose(pw["target_score"], p_eff, rel_tol=1e-15)
    assert pw["can_certify_below_on_sweep_loss"] is True

    spec = dict(
        game="chess",
        pool=csf.TARGET_POOL,
        target=1000,
        anchor_uci_elo=1320,
        effective_anchor_elo=1120.0,
        stockfish_version=csf.STOCKFISH_19_VERSION,
        stockfish_full_elo=csf.STOCKFISH_19_CCRL_FULL_ELO,
        stockfish_sha256=csf.STOCKFISH_19_SHA256,
        uci_options=dict(Threads=1, Hash=16, UCI_LimitStrength=True, UCI_Elo=1320),
        rules=csf.RULES,
        clock="v4blk+sf8ms",
        sampling="unit-sf19",
    )
    unit = dict(
        unit_id="u0",
        moves=["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"],
    )
    cand = "c" * 64
    opp = csf.opponent_id(spec)
    def _pgn(seat):
        w, bk = (cand, opp) if seat == 1 else (opp, cand)
        return "\n".join([
            '[Event "Quartz stockfish"]',
            '[Site "Local"]',
            '[Date "2027.01.02"]',
            '[Round "1"]',
            f'[White "{w}"]',
            f'[Black "{bk}"]',
            '[Result "1/2-1/2"]',
            '[TimeControl "v4blk+sf8ms"]',
            '[Termination "claim draw"]',
            '',
            '1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. Nf3 {[%emt 0:00:00.005]} Nf6 {[%emt 0:00:00.004]} 6. Ng1 {[%emt 0:00:00.005]} Ng8 {[%emt 0:00:00.004]} 1/2-1/2',
            '',
        ])
    campaign = dict(
        spec=spec,
        exclusions=[],
        attempts=[dict(candidate=cand, roster=[unit], results=[[_pgn(1), _pgn(-1)]])],
    )
    seals = csf.stamps(campaign)
    from quartz import panel_elo as pe
    rep = csf.audit(campaign, seals, candidate=cand, spec=pe._digest(spec), receipt=seals[-1]["receipt"])
    assert rep["effective_anchor_elo"] == 1120.0
    assert math.isclose(rep["sf_elo"], 1120.0, abs_tol=1e-12)
    assert rep["nominal_sf_elo_interval"] != rep["sf_elo_interval"]
    assert rep["human_elo"] is None

    bad = dict(campaign, spec=dict(spec, effective_anchor_elo=float("nan")))
    with pytest.raises(ValueError, match="effective_anchor_elo"):
        csf.stamps(bad)
