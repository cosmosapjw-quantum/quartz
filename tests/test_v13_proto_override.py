import pytest

from tools.v13 import proto_override as m


def state(player, legal, result=None):
    return dict(
        player=player, legal=legal, finished=result is not None, outcome_p1=result
    )


def test_separate_channels():
    root = state(-1, [1, 2])
    visits = [[1, 1.0]]

    def branch(*moves):
        return {
            (1,): state(1, [2]),
            (1, 2): state(-1, [], 1),
            (2,): state(1, [1]),
            (2, 1): state(-1, [], 0),
        }[moves]

    info = m.trace(root, 2, visits)
    assert info["certified_defense"] is None
    assert not info["in_support"]
    info = m.trace(root, 2, visits, branch)
    assert info["certified_defense"] == 2
    assert info["visit_probs"] == visits == [[1, 1.0]]
    assert m.trace(root, 1, visits, branch)["certified_defense"] is None
    for history in ((2, 1), (1, 2)):

        def altered(*moves, h=history):
            if moves == h:
                return state(-1, [], 1 if moves == (2, 1) else 0)
            return branch(*moves)

        assert m.trace(root, 2, visits, altered)["certified_defense"] is None


def test_invalid():
    root = state(1, [1, 2])
    for chosen, visits in [
        (False, [(1, 1)]),
        (1, [(1, 0.2)]),
        (3, [(1, 1)]),
        (2, [(1, float("nan"))]),
        (2, [(1, 1), (1, 0)]),
    ]:
        with pytest.raises(ValueError):
            m.trace(root, chosen, visits)
    assert m.trace(root, 2, [(2, 0), (1, 1)])["certified_defense"] is None
    assert not m.trace(root, 2, [(2, 0), (1, 1)])["in_support"]


def test_wrong_evidence_is_not_a_certificate():
    root = state(1, [1, 2])

    def after(*moves):
        if moves == (2, 1):
            return dict(finished=None)
        return state(-1, [1])

    with pytest.raises(ValueError):
        m.trace(root, 2, [(1, 1.0)], after)
    assert (
        m.trace(state(-1, [0]), 0, [(0, 1.0)], lambda *_: None)["certified_defense"]
        is None
    )


def test_omok_geometry():
    black = [0, 1, 2, 3, 5]
    white = [30, 31, 32, 33, 35]
    moves = [a for pair in zip(black, white, strict=True) for a in pair]
    assert 4 not in m.lines(moves, 1)
    assert 34 in m.lines(moves, -1)
    assert 4 in m.lines(moves[:-2], 1)


def test_pinned_cases():
    import json
    from pathlib import Path

    result = json.loads(m.HEADS.with_name("OVERRIDE.json").read_text())
    raw = json.loads(m.HEADS.read_text())
    assert result["heads"] == m.PIN == m.digest(m.HEADS)
    assert result["binary"] == raw["binary"]
    assert result["source"] == m.digest(Path(m.__file__))
    assert result["raw"] == raw["report_digest"]
    assert result["counts"] == dict(games=216, turns=12296, oracle_calls=8604)
    assert (
        result["distinct"]
        == result["distinct_boards"]
        == result["certified"]
        == len(result["cases"])
        == 18
    )
    assert not result["eligible_for_release"]
    for x in result["cases"]:
        assert m.fingerprint(x["history"]) == x["state"]
        assert x["player"] == -1 and x["sims"] == 152
        assert not x["in_support"] and x["chosen"] not in dict(x["visit_probs"])
        assert x["certified_defense"] == x["chosen"]
        assert m.lines(x["history"], 1) == x["threats"] == [x["chosen"]]
        assert m.lines(x["history"], -1) == x["own"] == []
