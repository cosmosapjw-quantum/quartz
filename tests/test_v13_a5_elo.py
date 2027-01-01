"""Coverage, replay integrity, identification and legacy regression tests."""

import hashlib
import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from quartz import elo as old
from tools.v13 import a5_elo as new

A, B, C, P = (i * 64 for i in "abcd")
META = dict(game="chess", protocol=P, anchor=A)


def pair(opening, w=1, b=1, *, candidate=B):
    o = hashlib.sha256(str(opening).encode()).hexdigest()
    props = dict(game="chess", protocol=P, opening=o)
    return [
        dict(**props, first=candidate, second=A, score_first=w),
        dict(**props, first=A, second=candidate, score_first=1 - b),
    ]


def slot(n, start=0, k=1):
    rows = [game for i in range(start, start + n) for game in pair(i)]
    return dict(
        checkpoint=k, candidate=B, openings=[r["opening"] for r in rows[::2]], rows=rows
    )


def test_diagnostic_frozen_and_seat_symmetry():
    rows = pair(0, 1, 0) + pair(1, 1, 0.5)
    stats = new.rate(rows, candidate=B, **META)
    assert stats == new.rate(list(reversed(rows)), candidate=B, **META)
    assert stats["pairs"] == 2 and stats["score"] == 0.625
    assert stats["elo"] == pytest.approx(400 * math.log10(5 / 3))
    flipped = new.rate(rows, game="chess", protocol=P, anchor=B, candidate=A)
    assert flipped["lower_score"] == pytest.approx(1 - stats["upper_score"])
    assert flipped["elo"] == pytest.approx(-stats["elo"])
    assert not stats["crossed"]
    with pytest.raises(ValueError):
        new.rate(rows, candidate=B, confirm=True, **META)


def test_draws_and_swapped_wins_have_same_score():
    a = new.rate(pair(0, 0.5, 0.5), candidate=B, **META)
    b = new.rate(pair(0, 0, 1), candidate=B, **META)
    assert a == b and a["elo"] == 0
    assert a["lower_score"] < 0.5 < a["upper_score"]


@pytest.mark.parametrize(
    "change",
    [
        {"game": "hex5"},
        {"protocol": C},
        {"opening": "foreign"},
        {"first": C},
        {"second": B},
        {"score_first": 0.25},
        {"score_first": None},
        {"score_first": True},
        {"score_first": float("nan")},
        {"void": True},
        {"opening": ""},
    ],
)
def test_malformed_mixed_or_unpaired(change):
    rows = pair(1)
    rows[0].update(change)
    with pytest.raises(ValueError):
        new.rate(rows, candidate=B, **META)


@pytest.mark.parametrize(
    "rows", [[], pair(1)[:1], pair(0) * 2, pair(0) + pair(1, candidate=C)]
)
def test_missing_duplicate_wrong_checkpoint(rows):
    with pytest.raises(ValueError):
        new.rate(rows, candidate=B, **META)


def test_registered_prefix_at_first_look_and_sweep():
    x = slot(1593)
    x["rows"] = x["rows"][:-2]
    before = new.campaign([x], **META)
    assert before["first_crossing"] is None
    x["rows"].extend(pair(1592))
    after = new.campaign([x], **META)
    entry = after["first_crossing"]
    assert entry["lower_elo"] == pytest.approx(1000.073186207)
    assert entry["elo"] is None and entry["upper_elo"] is None
    assert entry["elo_boundary"] == "positive"
    assert not new.rate(x["rows"], candidate=B, **META)["crossed"]
    json.dumps(after, allow_nan=False)
    z = new.rate(pair("loss", 0, 0), candidate=B, **META)
    assert z["elo_boundary"] == "negative" and z["lower_elo"] is None


def test_campaign_never_pools_checkpoints_or_aborted_slots():
    s1 = slot(1, start=10000)
    s1["rows"] = None
    s2 = slot(1593, k=2)
    result = new.campaign([s1, s2], **META)
    assert result["first_crossing"] is None
    assert result["attempts"][0]["void"]
    assert result["attempts"][1]["risk"] == pytest.approx(0.05 / 6)
    with pytest.raises(ValueError):
        new.campaign([s2], **META)
    with pytest.raises(ValueError):
        new.campaign([s1, slot(1, start=10000, k=2)], **META)


def test_registered_game_identity_and_prefix():
    with pytest.raises(ValueError):
        new.campaign([slot(1)], game="chess", protocol=P, anchor="gen_0")
    bad = slot(2)
    bad["rows"] = bad["rows"][2:]
    with pytest.raises(ValueError):
        new.campaign([bad], **META)
    with pytest.raises(ValueError):
        new.rate(pair(0), candidate=A, **META)


def test_exact_small_path_mixture_expectation_and_optional_stopping():
    # Three-point, non-Bernoulli score law. Equality under the null also
    # holds at the bounded stopping time first score 1 or time 4.
    law = {0: 0.25, 1: 0.5, 4: 0.25}
    mean = sum(i * p for i, p in law.items()) / 4
    for p in [mean, 0.7]:
        value = 0
        for path in itertools.product(law, repeat=4):
            probability = math.prod(law[i] for i in path)
            end = path.index(4) + 1 if 4 in path else 4
            counts = {i: path[:end].count(i) for i in set(path[:end])}
            value += probability * math.exp(new._log_e(counts, p))
        if p == mean:
            assert abs(value - 1) < 1e-13
        else:
            assert value < 1


def test_numeric_range_extreme_schedules():
    result = new._estimate({0: 1, 4: 10**7}, 1)
    assert result["lower_elo"] > 1000
    assert result["lower_score"] < result["score"] < result["upper_score"]
    assert math.isfinite(new._log_e({0: 10**7}, new.TARGET_SCORE))


def test_legacy_information_excludes_pseudo_games_and_does_not_clip():
    fit = old.fit_bradley_terry_elo([A, B, C], [(B, A, 1, 1)], reference_id=A)
    p = old.elo_delta_to_expected_score(fit["players"][B]["elo"])
    expected = 1 / (old.ELO_BETA * math.sqrt(p * (1 - p)))
    assert expected > 350
    assert fit["players"][B]["se"] == pytest.approx(expected)
    assert fit["_pairwise_se_fn"](A, B) == pytest.approx(expected)
    assert fit["_pairwise_se_fn"](B, C) is None
    assert not fit["players"][C]["comparable_to_reference"]
    assert not fit["diagnostics"]["direct_confirmation"]


def test_legacy_never_bridges_missing_game():
    left = SimpleNamespace(engine_black=A, engine_white=B, score_black=1, opening=[1])
    right = SimpleNamespace(engine_black=B, engine_white=A, score_black=0, opening=[1])
    void = SimpleNamespace(is_void=True)
    assert old.extract_color_swapped_pair_scores([left, void, void, right], A, B) == []
    assert old.extract_color_swapped_pair_scores([right, left], A, B) == [1]
    result = old.paired_or_trinomial_score_stats(2, 0, 2, pair_scores=np.array([0, 1]))
    assert result.num_pairs == 2
    with pytest.raises(ValueError):
        old.paired_or_trinomial_score_stats(4, 0, 0, pair_scores=[0, 0])


@pytest.mark.parametrize(
    "score,n", [(1, 0), (-0.1, 1), (2, 1), (math.inf, 2), (math.nan, 2), (1, 1.2)]
)
def test_legacy_bad_edges(score, n):
    with pytest.raises(ValueError):
        old.fit_bradley_terry_elo([A, B], [(A, B, score, n)])


@pytest.mark.parametrize("w", [True, -1, 0.5, math.nan])
def test_legacy_invalid_counts(w):
    with pytest.raises(ValueError):
        old.SelfContainedEloLadder().record_match(A, B, w, 0, 0)


def test_legacy_point_crossing_does_not_certify():
    graph = old.fit_bradley_terry_elo([A, B], [(B, A, 160, 160)], reference_id=A)
    assert graph["players"][B]["elo"] > 1000
    assert new.campaign([slot(80)], **META)["first_crossing"] is None


def test_precommitment_and_receipts_bind_history_and_future_schedules():
    first, second = slot(2), slot(2, start=3, k=2)
    prior = new.registration(
        **META, checkpoint=1, candidate=B, openings=first["openings"]
    )
    result = new.campaign([first, second], **META)
    assert result["attempts"][0]["registration"] == prior
    first["rows"][0]["score_first"] = 0
    changed = new.campaign([first, second], **META)
    assert changed["attempts"][0]["registration"] == prior
    assert (
        changed["attempts"][1]["registration"] != result["attempts"][1]["registration"]
    )
    assert changed["receipt"] != result["receipt"]
    with pytest.raises(ValueError):
        json.loads('{"x":1,"x":2}', object_pairs_hook=new._strict_object)
