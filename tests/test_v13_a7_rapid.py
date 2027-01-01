"""Offline mock data only. Never run with a real witness or publish a rating."""

import math
from copy import deepcopy
import json
import pytest
from quartz import panel_elo as pe, evaluation as ev

chess = pytest.importorskip("chess")
from quartz import chess_rapid as cr  # noqa: E402

h = pe._digest
C = h("frozen checkpoint")
S = dict(
    game="chess",
    pool="lichess/rapid",
    period="2026-12-01/2027-01-01",
    clock="600+0",
    rules="offline-standard-8ply-v1",
    target=1000,
    sampling="test only",
)


def game(u, seat, result, tail="5. d3 {[%clk 0:09:59]} d6 {[%clk 0:09:58]}"):
    w, b = (C, u["opponent"]) if seat == 1 else (u["opponent"], C)
    board = chess.Board()
    moves = [chess.Move.from_uci(m) for m in u["moves"]]
    opening = board.variation_san(moves)
    return (
        f'[Event "Quartz rapid"]\n[Site "Offline"]\n[Date "2027.01.01"]\n[Round "1"]\n'
        f'[White "{w}"]\n[Black "{b}"]\n[Result "{result}"]\n[TimeControl "600+0"]\n'
        f'[Termination "normal"]\n\n{opening} {tail} {result}\n'
    )


def campaign(n=1, won=False):
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "b1c3"]
    units, games = [], []
    board = chess.Board()
    for mv in moves:
        board.push_uci(mv)
    legal = [
        m.uci()
        for m in board.legal_moves
        if m.from_square not in [chess.D7, chess.E5, chess.F6, chess.C6]
        and m.to_square not in [chess.D6, chess.D3]
    ]
    for i in range(n):
        u = dict(
            opponent=h(["private", i]),
            moves=moves + [legal[i]],
            rating=1000,
            human=True,
            established=True,
            consent=True,
            attestation=h(["private proof", i]),
        )
        units.append(u)
        games.append([game(u, 1, "1-0"), game(u, -1, "0-1" if won else "1-0")])
    return dict(
        spec=deepcopy(S),
        exclusions=[h("excluded")],
        attempts=[dict(candidate=C, roster=units, results=games)],
    )


def prepared(z):
    seals = cr.stamps(z)
    return dict(
        witness=seals,
        candidate=C,
        spec=h(S),
        receipt=seals[-1]["receipt"],
        excluded=[h("excluded")],
    )


def test_pair_unit_and_exposure_identity():
    z = campaign()
    a = prepared(z)
    x = ev.TrainingEvaluator.evaluate_human(z, **a)
    assert x["score"] == 0.5 and x["pairs"] == 1
    assert x["performance_index"] == 1000
    assert x["human_elo"] is None and not x["human_1000"]
    moves = z["attempts"][0]["roster"][0]["moves"]
    from tools.v13.dev_replay import fingerprint

    assert cr.opening_id(moves) == fingerprint(moves)


def test_positive_boundary_and_prior_void():
    z = campaign(9, True)
    out = cr.audit(z, **prepared(z))
    assert out["human_1000"] and out["lower"] > 0.5
    assert out["performance_index"] is None and out["human_elo"] is None
    z["attempts"].insert(
        0,
        dict(
            candidate=h("earlier"),
            roster=[z["attempts"][0]["roster"].pop()],
            results=None,
        ),
    )
    z["attempts"][1]["results"].pop()
    z["attempts"][1]["results"] = [
        [s.replace('[Round "1"]', '[Round "2"]') for s in pair]
        for pair in z["attempts"][1]["results"]
    ]
    out = cr.audit(z, **prepared(z))
    assert out["attempt"] == 2 and not out["human_1000"]


@pytest.mark.parametrize("key", ["spec", "receipt", "candidate", "excluded", "witness"])
def test_pins(key):
    z = campaign()
    a = prepared(z)
    a[key] = [h("wrong")] if key in ("witness", "excluded") else h("wrong")
    with pytest.raises(ValueError):
        cr.audit(z, **a)


@pytest.mark.parametrize(
    "f,v",
    [
        ("pool", "chesscom"),
        ("game", "go"),
        ("target", 1001),
        ("clock", "60+0"),
        ("period", "2026-01-01/2026-12-01"),
        ("rules", "other"),
    ],
)
def test_pool(f, v):
    z = campaign()
    z["spec"][f] = v
    with pytest.raises(ValueError):
        cr.stamps(z)


@pytest.mark.parametrize(
    "f,v",
    [
        ("rating", 999),
        ("rating", 1000.0),
        ("consent", 0),
        ("human", 1),
        ("established", False),
        ("attestation", "x"),
        ("opponent", C),
    ],
)
def test_eligibility(f, v):
    z = campaign()
    z["attempts"][0]["roster"][0][f] = v
    with pytest.raises(ValueError):
        cr.stamps(z)


@pytest.mark.parametrize(
    "old,new",
    [
        ("e4", "e3"),
        ("d6", "d9"),
        ("d6", "--"),
        ("600+0", "600+1"),
        ("1-0\n", "0-1\n"),
        ("1-0\n", "1-0\n\n1-0"),
        ("2027.01.01", "2027.01.02"),
        ("09:59", "10:01"),
        ("09:58", "00:00"),
        (C, h("wrong")),
        ("d6 {[%clk 0:09:58]}", "d6"),
        ("d6 {[%clk 0:09:58]}", "d6 {[%clk 0:09:58]} 6. h3 {[%clk 0:10:00]}"),
        ("d6", "d6+"),
        ("d6", "d6 (5... h6)"),
        ("[Event", '[Event "x"]\n[Event'),
    ],
)
def test_raw_pgn(old, new):
    z = campaign()
    pair = z["attempts"][0]["results"][0]
    assert old in pair[0]
    pair[0] = pair[0].replace(old, new)
    with pytest.raises(ValueError):
        cr.stamps(z)


def test_registration_binds_exclusions_and_history():
    z = campaign()
    a = prepared(z)
    z["exclusions"].append(h("new"))
    with pytest.raises(ValueError):
        cr.audit(z, **a)
    z["exclusions"].append(cr.opening_id(z["attempts"][0]["roster"][0]["moves"]))
    with pytest.raises(ValueError):
        cr.stamps(z)


def test_void_is_sealed_but_not_a_result():
    z = campaign()
    before = prepared(z)
    z["attempts"][0]["results"] = None
    a = prepared(z)
    assert before["witness"][0]["registration"] == a["witness"][0]["registration"]
    assert before["receipt"] != a["receipt"]
    with pytest.raises(ValueError):
        cr.audit(z, **a)


def test_cli(tmp_path, monkeypatch, capsys):
    z = campaign()
    a = prepared(z)
    p = tmp_path / "study.json"
    q = tmp_path / "witness.json"
    p.write_text(json.dumps(z))
    q.write_text(json.dumps(a["witness"]))
    monkeypatch.setattr(
        "sys.argv",
        [
            "quartz-eval",
            "--human",
            str(p),
            str(q),
            "--candidate",
            C,
            "--spec",
            h(S),
            "--receipt",
            a["receipt"],
        ],
    )
    ev.main()
    assert json.loads(capsys.readouterr().out)["pairs"] == 1
    p.write_text('{"candidate":"x","candidate":"y"}')
    with pytest.raises(SystemExit):
        ev.main()


def test_mate_and_continuation():
    z = campaign()
    u = z["attempts"][0]["roster"][0]
    u["moves"] = "f2f3 e7e5 a2a3 a7a6 b2b3 b7b6 c2c3 c7c6".split()
    mate = "5. g4 {[%clk 0:09:59]} Qh4# {[%clk 0:09:58]}"
    pair = [game(u, s, "0-1", mate) for s in (1, -1)]
    z["attempts"][0]["results"] = [pair]
    assert cr.audit(z, **prepared(z))["score"] == 0.5
    pair[0] = game(u, 1, "1-0", mate)
    with pytest.raises(ValueError, match="terminal"):
        cr.stamps(z)
    pair[0] = game(u, 1, "0-1", mate + " 6. h3 {[%clk 0:09:58]}")
    with pytest.raises(ValueError, match="continued"):
        cr.stamps(z)


def test_flag_fall():
    z = campaign()
    u = z["attempts"][0]["roster"][0]
    pair = [game(u, s, "0-1").replace('"normal"', '"time forfeit"') for s in (1, -1)]
    z["attempts"][0]["results"] = [pair]
    assert cr.audit(z, **prepared(z))["score"] == 0.5
    pair[1] = pair[1].replace("0-1", "1-0")
    with pytest.raises(ValueError, match="flag outcome"):
        cr.stamps(z)


def test_mixture_boundary_without_parameter_fitting():
    # Direct independent 53-term product, endpoints X in {0,1}, first attempt.
    def e(w, lost):
        return sum(
            (2 ** (-j - 1)) * (1 + 2**-j) ** w * (1 - 2**-j) ** lost for j in range(53)
        )

    for n, w, lost in [(8, 1, 0), (44, 3, 1), (160, 13, 7), (330, 3, 2), (1480, 11, 9)]:
        blocks = n // (w + lost)
        assert (
            e((blocks - 1) * w, (blocks - 1) * lost)
            <= 80
            < e(blocks * w, blocks * lost)
        )
        assert pe._lower([blocks * lost, 0, 0, 0, blocks * w], math.log(80)) > 0.5
