import pytest
import torch
from tools.v13.models_v13 import ReaderV13
from tools.v13.alpha_reader import Inference


def tiny():
    g = torch.Generator().manual_seed(7551)
    return dict(
        X=torch.randn(2, 9, 40, generator=g),
        E=(3, 3),
        G=torch.randn(2, 16, generator=g),
        tok_mask=torch.ones(2, 9, dtype=torch.bool),
        A_src=torch.tensor([[-1, -1, 0], [2, 0, -1]]),
        A_dst=torch.tensor([[1, 2, 0], [1, -1, 0]]),
        A_type=torch.zeros(2, 3, dtype=torch.long),
        M=torch.tensor([[True, True, False], [True, True, True]]),
    )


def test_eval_only():
    with pytest.raises(ValueError):
        Inference(ReaderV13())
    with pytest.raises(ValueError):
        Inference(ReaderV13("covdir").eval())


def test_match_and_permute():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(7400)
        net = ReaderV13().eval()
        net.delta.weight.normal_()
        net.core.se.gamma.fill_(0.6)
        input = tiny()
        fast = Inference(net)
        logits, v, _, c, _ = net(input)
        t = fast(input)
        for name, z in zip(("logits", "value", "capsules"), (logits, v, c)):
            torch.testing.assert_close(z, t[name], rtol=0, atol=0)
        for name in ("A_src", "A_dst", "A_type", "M"):
            input[name] = input[name].flip(1)
        z = fast(input)
        torch.testing.assert_close(logits.flip(1), z["logits"])
        torch.testing.assert_close(v, z["value"])
