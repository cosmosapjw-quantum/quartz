"""Frozen-panel integrity, exact discreteness, and numerical stress tests."""

from hashlib import sha256
import json
import math
from itertools import product

import pytest
from quartz import panel_elo as pe


def sha(x):
    return sha256(str(x).encode()).hexdigest()


A, B, C, D, E, P = (sha(i) for i in "abcdep")
ARGS = dict(game="test", protocol=P, anchors=dict(random=A, initial=B, incumbent=C))
KW = dict(**ARGS, candidate=D)


def games(i=0, candidate=D, scores=(1, 1, 0, 1, 0.5, 0.5), rolling=None):
    rows = []
    for index, opp in enumerate([A, B, C] + ([rolling] if rolling else [])):
        for seat in range(2):
            s = scores[index * 2 + seat]
            rows.append(
                dict(
                    game="test",
                    protocol=P,
                    opening=sha(i),
                    first=opp if seat else candidate,
                    second=candidate if seat else opp,
                    score_first=1 - s if seat else s,
                )
            )
    return rows


def test_estimator_symmetry_identity_and_split():
    rows = games() + games(1, scores=(1,) * 6)
    x = pe.rate_panel(rows, **KW)
    assert pe.rate_panel(reversed(rows), **KW) == x
    p = x["panel"]
    assert (p["blocks"], p["games"], p["wins"], p["draws"], p["losses"]) == (
        2,
        12,
        9,
        2,
        1,
    )
    assert p["score"] == 10 / 12
    assert p["elo"] == pytest.approx(400 * math.log10(5))
    assert x["by_anchor"]["random"]["saturated"]
    assert x["by_anchor"]["incumbent"]["score"] == 0.75
    assert p["lower_score"] < p["score"] < p["upper_score"]
    assert not x["crossed"] and x["human_elo"] is None and not x["human_1000"]
    reversed_wdl = [dict(r, score_first=1 - r["score_first"]) for r in rows]
    rev = pe.rate_panel(reversed_wdl, **KW)
    assert rev["panel"]["elo"] == pytest.approx(-p["elo"])
    assert rev["panel"]["upper_score"] == pytest.approx(1 - p["lower_score"])
    assert rev["panel_id"] == x["panel_id"]


def test_rolling_and_discordance_do_not_recenter_panel():
    x = pe.rate_panel(games(), **KW)
    alias = pe.rate_panel(games(), **KW, rolling=C)
    mixed = pe.rate_panel(
        games(rolling=E, scores=(1, 1, 0, 1, 0.5, 0.5, 0, 0)), **KW, rolling=E
    )
    assert alias["rolling"]["alias"] == "incumbent"
    assert mixed["rolling"]["score"] == 0
    assert x["panel"] == alias["panel"] == mixed["panel"]
    assert x["panel_id"] == alias["panel_id"] == mixed["panel_id"]
    assert x["by_anchor"] == mixed["by_anchor"]
    switched = pe.rate_panel(
        games(), **dict(KW, anchors=dict(random=A, initial=C, incumbent=B))
    )
    assert switched["panel_id"] != x["panel_id"]


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "bad"},
        {"game": "different"},
        {"opening": " "},
        {"opening": ""},
        {"first": "foreign"},
        {"second": D},
        {"score_first": None},
        {"score_first": 0.25},
        {"score_first": True},
        {"score_first": float("nan")},
        {"extra": "eval"},
        {"opening": sha(123)},
        {"first": None},
    ],
)
def test_invalid_game(bad):
    rows = games()
    rows[0].update(bad)
    with pytest.raises(ValueError):
        pe.rate_panel(rows, **KW)


@pytest.mark.parametrize(
    "delta",
    [
        {"anchors": dict(random=A, initial=A, incumbent=C)},
        {"anchors": dict(random=A, initial=B)},
        {"candidate": B},
        {"checkpoint": 0},
        {"checkpoint": True},
        {"rolling": D},
        {"checkpoint": 1.0},
        {"rolling": E},
        {"checkpoint": 10**500},
    ],
)
def test_invalid_manifest(delta):
    with pytest.raises(ValueError):
        pe.rate_panel(games(), **dict(KW, **delta))


@pytest.mark.parametrize(
    "rows", [[], games()[:-1], games() * 2, games() + games(2)[:2]]
)
def test_incomplete_duplicate_or_empty(rows):
    with pytest.raises(ValueError):
        pe.rate_panel(rows, **KW)


@pytest.mark.parametrize("v,sign", [(0, "negative"), (1, "positive"), (0.5, None)])
def test_endpoints(v, sign):
    r = pe.rate_panel([g for i in range(200) for g in games(i, scores=(v,) * 6)], **KW)
    json.dumps(r, allow_nan=False)
    stat = r["panel"]
    assert stat["score"] == v and stat["elo_boundary"] == sign
    assert stat["elo"] is None if sign else stat["elo"] == 0
    if v == 1:
        assert stat["upper_elo"] is None and stat["lower_elo"] > 0


def test_uninformative_identical_anchors_and_correlation():
    # Perfect dependence inside each six-game block gives *one* observation.
    x = pe.rate_panel(games(scores=(1,) * 6) + games(1, scores=(0,) * 6), **KW)
    for a in x["by_anchor"].values():
        assert a["lower_score"] == x["panel"]["lower_score"]
        assert a["upper_score"] == x["panel"]["upper_score"]


def test_all_discrete_blocks():
    observed = set()
    for seq in product((0, 0.5, 1), repeat=6):
        blocks = pe._blocks(games(scores=seq), **KW)
        observed.add(sum(blocks[sha(0)].values()))
    assert observed == set(range(13))


def test_campaign_registration_and_overwrite_resistance():
    item = dict(checkpoint=1, candidate=D, openings=[sha(0), sha(1)], rows=games())
    staged = pe.registration(**KW, openings=item["openings"], checkpoint=1)
    void = dict(checkpoint=2, candidate=E, openings=[sha(2)], rows=None)
    report = pe.campaign([item, void], **ARGS)
    assert report["attempts"][0]["registration"] == staged
    assert report["attempts"][1]["void"]
    assert report["receipt"] != pe.campaign([item], **ARGS)["receipt"]
    with pytest.raises(ValueError):
        pe.campaign([dict(item, rows=games(1))], **ARGS)
    with pytest.raises(ValueError):
        pe.campaign([item, dict(void, openings=[sha(1)])], **ARGS)
    with pytest.raises(ValueError):
        pe.campaign([void], **ARGS)
    with pytest.raises(ValueError):
        pe.campaign([dict(item, anchors=ARGS["anchors"])], **ARGS)
    with pytest.raises(ValueError):
        pe.campaign([item], **dict(ARGS, protocol="not_frozen"))


def test_paired_comparison_and_binding():
    x = dict(**KW, rows=games())
    y = dict(**ARGS, candidate=E, rows=games(candidate=E, scores=(0,) * 6))
    c = pe.compare_panels(x, y)
    assert c["score_delta"] == pytest.approx(2 / 3)
    assert c["lower_delta"] < c["score_delta"] < c["upper_delta"]
    assert c["lower_delta"] == pytest.approx(-pe.compare_panels(y, x)["upper_delta"])
    with pytest.raises(ValueError):
        pe.compare_panels(x, x)
    with pytest.raises(ValueError):
        pe.compare_panels(x, dict(y, rows=games(1, candidate=E)))
    with pytest.raises(ValueError):
        pe.compare_panels(x, dict(y, checkpoint=2))
    with pytest.raises(ValueError):
        pe.compare_panels(x, dict(y, anchors=dict(random=A, initial=C, incumbent=B)))


def test_cli(tmp_path, monkeypatch, capsys):
    src = tmp_path / "ledger.json"
    src.write_text(json.dumps(dict(**KW, rows=games())))
    monkeypatch.setattr("sys.argv", ["quartz-eval", str(src)])
    pe.main()
    assert json.loads(capsys.readouterr().out)["panel"]["games"] == 6
    src.write_text('{"candidate":"a","candidate":"x"}')
    with pytest.raises((ValueError, SystemExit)):
        pe.main()


def test_mixture_matches_independent_high_precision():
    from decimal import Decimal as D, localcontext

    with localcontext() as ctx:
        ctx.prec = 70
        for den in (4, 12, 24):
            for i in range(den + 1):
                # One repeated atom plus one maximal value. At i=0 the first stake vanishes.
                hist = [0] * (den + 1)
                hist[i] += 5
                hist[-1] += 1
                for q in (D("0.25"), D("0.5"), D("0.875")):
                    mixture = D(0)
                    for j in range(53):
                        lam = D(2) ** (-j)
                        mix1 = 1 + lam * (D(i) / (den * q) - 1)
                        mix2 = 1 + lam * (1 / q - 1)
                        mixture += lam * mix1**5 * mix2 / 2
                    assert pe._log_e(hist, den, float(q)) == pytest.approx(
                        float(mixture.ln()), abs=1e-13
                    )


def test_false_crossing_exact_paths_and_attempt_spending():
    # Fair binary opening blocks, dependence allowed among all six games.
    # Absorb each path at the first positive rejection of the true mean.
    from collections import Counter

    claim_risk = pe.RISK / (pe.CLAIMS * 2)
    cutoff = math.log(2 / claim_risk)
    surviving = Counter({0: 1})
    rejected = 0
    for n in range(1, 31):
        new = Counter()
        rejected *= 2
        for wins, count in surviving.items():
            for w in (wins, wins + 1):
                if pe._log_e([n - w, 0, 0, 0, w], 4, 0.5) > cutoff:
                    rejected += count
                else:
                    new[w] += count
        surviving = new
        assert sum(new.values()) + rejected == 2**n
        assert rejected / 2**n <= claim_risk / 2
    assert rejected > 0
    assert math.fsum(
        pe.CLAIMS * pe.RISK / (pe.CLAIMS * k * (k + 1)) for k in range(1, 10001)
    ) == pytest.approx(pe.RISK * (1 - 1 / 10001))


def test_no_extra_credit_from_same_rolling_anchor():
    with pytest.raises(ValueError):
        pe.rate_panel(games(rolling=C, scores=(1,) * 8), **KW, rolling=C)


def test_precommitment_binds_every_role_and_checkpoint():
    item = dict(**KW, checkpoint=1, openings=[sha(1), sha(2)])
    original = pe.registration(**item)
    for changes in [
        dict(rolling=E),
        dict(candidate=E),
        dict(protocol=E),
        dict(game="other"),
        dict(anchors=dict(random=A, initial=C, incumbent=B)),
        dict(openings=[sha(2), sha(1)]),
        dict(checkpoint=2, previous=E),
    ]:
        assert pe.registration(**dict(item, **changes)) != original
    for changes in [
        dict(previous=E),
        dict(checkpoint=2),
        dict(rolling="x"),
        dict(openings=[sha(1), sha(1)]),
        dict(candidate="x"),
        dict(openings=[]),
    ]:
        with pytest.raises(ValueError):
            pe.registration(**dict(item, **changes))
