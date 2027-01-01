import pytest
from tools.v13.alpha_runtime import history, request


@pytest.mark.parametrize(
    "lane,moves",
    [
        ("hex5", [-1]),
        ("chess", [23]),
        ("bad", []),
        ("gomoku7", [True]),
        ("gomoku7", [49]),
        ("hex5", "0,1"),
        ("chess", ["foo"]),
        ("othello8", [0.0]),
    ],
)
def test_invalid(lane, moves):
    with pytest.raises(ValueError):
        history(lane, moves)


def test_ok():
    assert history("chess", ["e2e4", "e7e5"]) == ["e2e4", "e7e5"]
    assert history("othello8", [64]) == [64]
    x = request("hex5", [1], True, "veto", 31, False)
    assert (
        x["gq4"] == "veto"
        and x["require_evaluator"]
        and x["budget_scope"] == "request"
        and x["hard_budget"]
    )
    assert "gq4" not in request("hex5", [1], False, "off", 31, False)
    with pytest.raises(ValueError):
        request("go9_cn", [], True, "proof", 31, False)
    with pytest.raises(ValueError):
        request("hex5", [], False, "policy", 31, False)


@pytest.mark.parametrize("seed", [True, -1, 2**63])
def test_seed_range(seed):
    with pytest.raises(ValueError):
        request("hex5", [], False, "proof", seed, False)
    assert request("hex5", [], False, "proof", 2**63 - 1, False)["seed"] == 2**63 - 1
