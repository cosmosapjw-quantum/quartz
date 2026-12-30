import pytest
from tools.v13.fusion_reader import checked, policy


def test_policy_is_independent_of_outcome():
    row = dict(chosen_idx=1, visit_probs=[[0, 1.0]], legal=[0, 1], player=1)
    proof = dict(
        chosen=1, safe=[1], legal=[0, 1], visited=[0], target=[[1, 1.0]], player=1
    )
    assert checked(row, proof) == 1
    assert policy("visit", row, proof) == [[0, 1.0]]
    assert policy("mask", row, proof) == []
    for z in (-1, 0, 1):
        assert policy("proof", dict(row, z=z), proof) == [[1, 1.0]]
    for change in (
        dict(safe=[]),
        dict(safe=[1, 0]),
        dict(player=-1),
        dict(visited=[1]),
        dict(target=[[0, 1.0]]),
    ):
        with pytest.raises(ValueError):
            policy("proof", row, {**proof, **change})
