"""Tests for A8 source-migration chain integrity and tactical separation."""

import shutil
import pytest
from tools.v13 import a8_cycle as c8, a8_sources as s8
from tools.v13.dev_replay import fingerprint


def test_a8_sources_fail_closed_on_tamper(tmp_path, monkeypatch):
    name = "quartz/evaluation.py"
    live = tmp_path / name
    live.parent.mkdir(parents=True)
    snap = tmp_path / "sources"
    arch = snap / (name + ".before")
    arch.parent.mkdir(parents=True)
    shutil.copyfile(s8.ROOT / name, live)
    shutil.copyfile(s8.SNAPSHOT / (name + ".before"), arch)
    monkeypatch.setattr(s8, "ROOT", tmp_path)
    monkeypatch.setattr(s8, "SNAPSHOT", snap)
    old, new = s8.PAIRS[name]
    from tools.v13 import a9_sources as s9

    expected = s9.live_successor(name, new)
    assert s8.live_successor(name, old) == expected
    assert s8.historical_a7(live) == old

    live.write_bytes(live.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="migration drift"):
        s8.historical_a7(live)


def test_claim_draw_replay_and_rows_for_a8():
    chess = pytest.importorskip("chess")
    opening = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    tail = ["g1f3", "g8f6", "f3g1", "f6g8"]
    b = chess.Board()
    for m in opening:
        b.push_uci(m)
    turns = []
    for i, mv in enumerate(tail):
        side = 1 if b.turn else -1
        turns.append(
            dict(
                actor="G1" if side == 1 else "clone",
                side=side,
                idx=i,
                move=mv,
                seed=1,
                pi=None,
                sims=0,
                blocks=0,
                ns=0,
                orbit=f"o-{i}",
                position=fingerprint(b.epd()),
                fact=dict(kind="claimable_draw", exact_value=0.0, claim_draw=True),
            )
        )
        b.push_uci(mv)
    assert b.outcome(claim_draw=False) is None and b.can_claim_draw()
    op = dict(moves=opening, indices=list(range(8)), opening_hash=fingerprint(opening))
    g = dict(
        index=0,
        seat=1,
        actors=["G1", "clone"],
        clock="virtual",
        opening=op["opening_hash"],
        winner=0,
        moves=opening + tail,
        turns=turns,
        termination="CLAIM_DRAW",
    )

    class _DummyEnc:
        def read(self, lane, ids):
            raise AssertionError("should not be called when sims=0")

    class _DummyLearn:
        pass

    assert "claim draw" in c8.replay_game(g, op, "test")
    assert c8.rows_for_a8(g, op, _DummyEnc(), _DummyLearn()) == []

    # Non-claimable 2-fold position must be rejected by both replay_game and rows_for_a8.
    op2 = dict(
        moves=opening[:4],
        indices=list(range(4)),
        opening_hash=fingerprint(opening[:4]),
    )
    bad = dict(g, moves=opening[:4], turns=[], termination="CLAIM_DRAW")
    with pytest.raises(ValueError, match="claim draw"):
        c8.replay_game(bad, op2, "test")
    with pytest.raises(ValueError, match="claim draw"):
        c8.rows_for_a8(bad, op2, _DummyEnc(), _DummyLearn())
