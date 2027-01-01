import pytest
from tools.v13.a5_train import ARMS, masks, summarize


def test_zero_policy_exact_value_only():
    torch = pytest.importorskip("torch")
    b = dict(pi=torch.ones(4, 2) / 2, end=torch.tensor([False, True, True, True]))
    a, z = [masks(b, 1, 2, s) for s in (0, 1)]
    assert torch.equal(a["pi"], z["pi"])
    assert a["pi"].sum(1).tolist() == [1, 0, 0, 1]
    assert a["end"].tolist() == [False, False, False, True]
    assert z["end"].tolist() == b["end"].tolist()
    assert b["pi"].sum() == 4
    for batch, expected in [(a, 0), (z, -2)]:
        logits = torch.ones(4, 2, requires_grad=True)
        val = torch.zeros(4, requires_grad=True)
        loss = (
            -(batch["pi"] * logits.log_softmax(1)).sum()
            + ((val - 1).square() * batch["end"]).sum()
        )
        loss.backward()
        assert val.grad[1].item() == expected
        assert logits.grad[1:3].abs().sum() == 0
    assert len(set(ARMS)) == 6


def test_false_zero_regret():
    q = summarize([dict(y=-1, v=1, r=0), dict(y=0, v=0, r=0)])
    assert q["regret"] == 0 and q["wrong_sign"] == q["decisive"] == 1 and q["mse"] == 2
