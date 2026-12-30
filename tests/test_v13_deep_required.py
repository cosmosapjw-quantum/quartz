import pytest
from tools.v13.deep_required import inspect


def test_required_separates_mask():
    z = dict(
        chosen_idx=5,
        evaluator_loaded=True,
        sims_total=16,
        gpu_blocks=1,
        blocks=1,
        root_value=0.0,
        visit_probs=[[1, 1.0]],
    )
    assert inspect(z, [3], 5) == "mask_policy_loss"
    assert inspect(dict(z, visit_probs=[[5, 1.0]]), [3], 5) == "retained"
    for k, b in (
        ("value_available", False),
        ("root_value", None),
        ("gpu_blocks", 0),
        ("chosen_idx", 1),
        ("policy_source", "certified_unique_defense"),
    ):
        with pytest.raises(ValueError):
            inspect({**z, k: b}, [3], 5)
