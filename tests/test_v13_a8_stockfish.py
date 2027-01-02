"""Offline tests for the Stockfish-anchored Elo 1000 evaluator & cutoff gate."""

from copy import deepcopy
import json
import math
import pytest

chess = pytest.importorskip("chess")

from quartz import chess_stockfish as csf, evaluation as ev, panel_elo as pe  # noqa: E402
from tools.v13 import a8_cycle as c8  # noqa: E402

h = pe._digest
CAND = h("a8 candidate checkpoint")
SF_SHA = h("stockfish 16 binary")
SPEC = dict(
    game="chess",
    pool="stockfish/uci_elo",
    target=1000,
    anchor_uci_elo=1320,
    stockfish_sha256=SF_SHA,
    uci_options=dict(
        Threads=1,
        Hash=16,
        UCI_LimitStrength=True,
        UCI_Elo=1320,
    ),
    rules="fide-standard-8ply-v1",
    clock="v4blk+sf8ms",
    sampling="test only",
)


def _legal_openings(n):
    base = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "b1c3"]
    b = chess.Board()
    for m in base:
        b.push_uci(m)
    # Exclude moves that conflict with mate sequence or d6/d3 below.
    choices = [m.uci() for m in sorted(b.legal_moves, key=lambda x: x.uci())]
    return [base + [choices[i]] for i in range(n)]


def _mate_pgn(moves, seat, result="0-1", k=1, term="normal", tail="5. g4 Qh4#"):
    opp = csf.opponent_id(SPEC)
    w, bk = (CAND, opp) if seat == 1 else (opp, CAND)
    b = chess.Board()
    opening = b.variation_san([chess.Move.from_uci(m) for m in moves])
    return (
        f'[Event "Quartz stockfish"]\n[Site "Local"]\n[Date "2027.01.02"]\n[Round "{k}"]\n'
        f'[White "{w}"]\n[Black "{bk}"]\n[Result "{result}"]\n[TimeControl "v4blk+sf8ms"]\n'
        f'[Termination "{term}"]\n\n{opening} {tail} {result}\n'
    )


def _campaign(n=1, cand_wins=False, use_claim_draw=False):
    units, games = [], []
    if use_claim_draw:
        moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
        u = dict(unit_id="rep-0", moves=moves)
        units.append(u)
        tail = "5. Nf3 Nf6 6. Ng1 Ng8"
        games.append([_mate_pgn(moves, s, "1/2-1/2", term="claim draw", tail=tail) for s in (1, -1)])
    else:
        base_mate = ["f2f3", "e7e5", "a2a3", "a7a6", "b2b3", "b7b6", "c2c3", "c7c6"]
        # Use distinct legal 8-ply openings leading to Fool's mate pattern by Black.
        # Vary White's move 2/3 or Black's innocuous move on ply 8.
        board = chess.Board()
        for m in ["f2f3", "e7e5", "a2a3", "a7a6", "b2b3", "b7b6", "c2c3"]:
            board.push_uci(m)
        safe = []
        for m in sorted(board.legal_moves, key=lambda x: x.uci()):
            t = board.copy()
            t.push(m)
            if t.is_game_over():
                continue
            try:
                t.push_san("g4")
                mv_mate = t.parse_san("Qh4#")
                if t.san(mv_mate) == "Qh4#":
                    safe.append(m.uci())
            except ValueError:
                pass
            if len(safe) == n:
                break
        assert len(safe) == n
        for i, mv8 in enumerate(safe):
            moves = ["f2f3", "e7e5", "a2a3", "a7a6", "b2b3", "b7b6", "c2c3", mv8]
            units.append(dict(unit_id=f"u-{i:02d}", moves=moves))
            # White loses (0-1) and Black wins (0-1) -> pair mean 0.5 (> p*=0.136846).
            games.append([_mate_pgn(moves, 1, "0-1"), _mate_pgn(moves, -1, "0-1")])
    return dict(
        spec=deepcopy(SPEC),
        exclusions=[h("prior excluded")],
        attempts=[dict(candidate=CAND, roster=units, results=games)],
    )


def _prepared(z):
    seals = csf.stamps(z)
    return dict(
        witness=seals,
        candidate=CAND,
        spec=h(SPEC),
        receipt=seals[-1]["receipt"],
        excluded=[h("prior excluded")],
    )


def test_target_score_exact_logistic_identity():
    p_star = csf.target_score(1000, 1320)
    assert math.isclose(p_star, 1.0 / (1.0 + 10.0**0.8), rel_tol=1e-15)
    assert math.isclose(p_star, 0.13680688860321, rel_tol=1e-12)
    assert math.isclose(csf.sf_elo_from_score(p_star, 1320), 1000.0, abs_tol=1e-12)
    assert math.isclose(csf.sf_elo_from_score(0.5, 1320), 1320.0, abs_tol=1e-12)
    assert csf.sf_elo_from_score(0.0, 1320) is None
    assert csf.sf_elo_from_score(1.0, 1320) is None


def test_zero_score_has_finite_upper_bound_and_never_crosses():
    hist_zero = [10, 0, 0, 0, 0]
    barrier = math.log(2.0 / (pe.RISK / 2.0))
    lo = pe._lower(hist_zero, barrier)
    hi = 1.0 - pe._lower(hist_zero[::-1], barrier)
    assert lo == 0.0 and 0.0 < hi < 1.0
    assert csf.sf_elo_from_score(lo, 1320) is None
    assert csf.sf_elo_from_score(hi, 1320) is not None


def test_claim_draw_and_forged_claim_draw_rejected():
    z = _campaign(use_claim_draw=True)
    out = ev.TrainingEvaluator.evaluate_stockfish(z, **_prepared(z))
    assert out["score"] == 0.5 and out["draws"] == 2
    assert math.isclose(out["sf_elo"], 1320.0, abs_tol=1e-12)
    assert out["human_elo"] is None and out["human_1000"] is False
    # Forged claim draw with only 2-fold repetition must fail.
    bad = deepcopy(z)
    bad["attempts"][0]["results"][0][0] = bad["attempts"][0]["results"][0][0].replace(
        "5. Nf3 Nf6 6. Ng1 Ng8", "5. a3 a6"
    )
    with pytest.raises(ValueError, match="claim draw"):
        csf.stamps(bad)


def test_crossing_and_permit_gate(monkeypatch, tmp_path):
    # 9 pairs each scoring 0.5 (White loses 0, Black wins 1) -> mean 0.5 vs p*=0.136846 crosses sf_1000!
    z = _campaign(n=9, cand_wins=True)
    prep = _prepared(z)
    out = csf.audit(z, **prep)
    assert out["score"] == 0.5
    assert out["lower"] > csf.target_score(1000, 1320)
    assert out["sf_1000"] is True and out["above_target"] is True
    assert out["human_elo"] is None and out["human_1000"] is False

    # Wire into a8_cycle.permit() with matching SF binary digest.
    fake_sf = tmp_path / "sf"
    fake_sf.write_bytes(b"fake-sf")
    monkeypatch.setenv("SF", str(fake_sf))
    z_sf = deepcopy(z)
    z_sf["spec"]["stockfish_sha256"] = c8.digest(fake_sf)
    opp_new = csf.opponent_id(z_sf["spec"])
    opp_old = csf.opponent_id(SPEC)
    z_sf["attempts"][0]["results"] = [
        [p.replace(opp_old, opp_new) for p in pair]
        for pair in z_sf["attempts"][0]["results"]
    ]
    seals = csf.stamps(z_sf)
    seal = (z_sf, seals, h(z_sf["spec"]), seals[-1]["receipt"])
    # Retires external Stockfish training games!
    assert c8.permit(True, CAND, [h("prior excluded")], seal) is False
    assert c8.permit(False, CAND, [], None) is False
    assert c8.permit(True, CAND, [], None) is True
    # Tampered Stockfish binary SHA must fail closed.
    fake_sf.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="stockfish anchor mismatch"):
        c8.permit(True, CAND, [h("prior excluded")], seal)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pool", "lichess/rapid"),
        ("game", "go"),
        ("anchor_uci_elo", 1000),
        ("anchor_uci_elo", 3191),
        ("rules", "other"),
    ],
)
def test_invalid_spec_rejected(field, value):
    z = _campaign(use_claim_draw=True)
    z["spec"][field] = value
    with pytest.raises(ValueError):
        csf.stamps(z)


def test_uci_options_tamper_rejected():
    for bad_opts in [
        dict(Threads=1, Hash=16, UCI_LimitStrength=False, UCI_Elo=1320),
        dict(Threads=2, Hash=16, UCI_LimitStrength=True, UCI_Elo=1320),
        dict(Threads=1, Hash=16, UCI_LimitStrength=True, UCI_Elo=1400),
    ]:
        z = _campaign(use_claim_draw=True)
        z["spec"]["uci_options"] = bad_opts
        with pytest.raises(ValueError):
            csf.stamps(z)


def test_target_env_fail_closed():
    assert c8.target({}) is None
    with pytest.raises(ValueError, match="partial"):
        c8.target({"A8_SF_CAMPAIGN": "only-one"})


def test_void_latest_and_reused_opening_rejected():
    z = _campaign(use_claim_draw=True)
    z["attempts"][0]["results"] = None
    with pytest.raises(ValueError, match="void"):
        csf.audit(z, **_prepared(z))

    z2 = _campaign(n=2)
    z2["attempts"][0]["roster"][1]["moves"] = list(z2["attempts"][0]["roster"][0]["moves"])
    with pytest.raises(ValueError, match="reused"):
        csf.stamps(z2)


def test_cli_stockfish_and_stamps(tmp_path, monkeypatch, capsys):
    z = _campaign(use_claim_draw=True)
    prep = _prepared(z)
    camp_file = tmp_path / "c.json"
    wit_file = tmp_path / "w.json"
    camp_file.write_text(json.dumps(z))
    wit_file.write_text(json.dumps(prep["witness"]))
    monkeypatch.setattr(
        "sys.argv",
        ["quartz-eval", "--stockfish", "--stamps", str(camp_file)],
    )
    ev.main()
    stamps_out = json.loads(capsys.readouterr().out)
    assert stamps_out["witness"] == prep["witness"]
    monkeypatch.setattr(
        "sys.argv",
        [
            "quartz-eval",
            "--stockfish",
            str(camp_file),
            str(wit_file),
            "--candidate",
            CAND,
            "--spec",
            prep["spec"],
            "--receipt",
            prep["receipt"],
        ],
    )
    ev.main()
    aud = json.loads(capsys.readouterr().out)
    assert aud["pairs"] == 1 and aud["scale"] == csf.SCALE


def test_calibrate_ladder_fixed_slope_one():
    fit = csf.calibrate_ladder(
        matches=[("sf_1320", "sf_1450", 3, 2, 5), ("cand", "sf_1320", 2, 2, 6)],
        anchors=[
            dict(id="sf_1320", engine_hash=SF_SHA, target_elo=1320.0),
            dict(id="sf_1450", engine_hash=SF_SHA, target_elo=1450.0),
        ],
    )
    assert fit["slope_a"] == 1.0 and fit["diagnostic_only"] is True
    assert fit["players"]["cand"]["calibrated_sf_elo"] < fit["players"]["sf_1320"]["calibrated_sf_elo"]
