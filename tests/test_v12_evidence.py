"""The legacy A/B accepted equal missing fields, even on two error responses."""
import pytest

SHA = "a" * 64
GOOD = dict(move=1, chosen_idx=1, move_str="1", root_value=0.5, blocks=2,
            sims_total=32, visit_probs=[[1, .75], [2, .25]], evaluator_sha256=SHA,
            evaluator_loaded=True, clock="virtual", budget_scope="search")


def check(ref, cand):
    from tools.release.v12_evidence import compare
    compare([1], ref, cand, SHA, {1: {1, 2}})


def test_positive():
    check([(1, GOOD)], [(1, GOOD)])


@pytest.mark.parametrize("patch", [
    {"visit_probs": None}, {"error": "timeout"}, {"error_code": "bad"},
    {"root_value": float("nan")}, {"visit_probs": [[1, .99]]},
    {"visit_probs": [[3, 1.0]]}, {"visit_probs": [[1, .5], [1, .5]]},
    {"visit_probs": [[1, float("nan")]]}, {"visit_probs": [[1, 2], [2, -1]]},
    {"chosen_idx": 3}, {"evaluator_sha256": "b"*64}, {"evaluator_loaded": False},
    {"move_str": None}, {"sims_total": True}, {"clock": "wall"},
])
def test_equal_invalid(patch):
    row = {k:v for k,v in (GOOD | patch).items() if v is not None}
    with pytest.raises(ValueError):
        check([(1, row)], [(1, row)])


@pytest.mark.parametrize("rows", [[], [(2, GOOD)], [(1, GOOD)]*2,
                                  [(1, GOOD | {"root_value": .6})]])
def test_join(rows):
    with pytest.raises(ValueError):
        check([(1, GOOD)], rows)


def test_config():
    from tools.release.v12_evidence import configured
    for cfg in ({}, {"configured": False}, {"configured": True, "evaluator_sha256": "b"*64}):
        with pytest.raises(ValueError):
            configured(cfg, SHA)


def test_withdrawn():
    from tools.release.v12_evidence import withdrawals, fold
    lines = [b'{"tag":"c14","accepted_equivalence":true}\n',
             b'{"tag":"c14_vs_v110","accepted_equivalence":true}\n']
    events = withdrawals(lines, SHA)
    assert not any(fold(lines, events, SHA).values())
    for bad in ([], events[:1], events[::-1], events + events,
                [events[0] | {"refs":[]}, events[1]]):
        with pytest.raises(ValueError):
            fold(lines, bad, SHA)
    with pytest.raises(ValueError):
        fold([lines[0]+b' ', lines[1]], events, SHA)
