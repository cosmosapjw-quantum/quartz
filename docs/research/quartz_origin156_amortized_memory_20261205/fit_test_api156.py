"""Verification-only API using the actual retained SmallNet and155 loss contract."""

from pathlib import Path
import sys

PARENT_D = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205/docs/research/quartz_origin155_causal_memory_20261205"
)
sys.path.insert(0, str(PARENT_D))
import research155 as parent

L = parent.L
gap_tensors = parent.gap_tensors
loss_parts = parent.loss_parts
measure = parent.measure


def loss_parts_from_outputs(logits, prediction, data, gaps, lam=0.0):
    torch = L.torch_runtime()
    x, mask, policy, value = data
    assert bool((mask == gaps["mask"]).all())
    logprob = torch.log_softmax(logits.masked_fill(~mask, -1e9), 1)
    ce = -(policy.detach() * logprob).sum(1)
    mse = (prediction - value.detach()).square()
    zbest = logits.masked_fill(~gaps["best"], -1e9).max(1).values
    hinge = (
        (gaps["gap"] + logits - zbest[:, None]).masked_fill(~mask, -1e9).max(1).values
    )
    assert bool(torch.isfinite(hinge).all()) and bool((hinge >= -1e-6).all())
    objective = (ce + mse + lam * hinge).mean()
    assert bool(torch.isfinite(objective))
    return objective, ce.mean(), mse.mean(), hinge.mean(), logits


def fixture_data(actions=2, n=2, target=None, zero_model=True):
    torch = L.torch_runtime()
    torch.manual_seed(1560506)
    net = L.Net(actions)
    if zero_model:
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
    x = torch.zeros((n, 256), dtype=torch.float32)
    if not zero_model:
        x = torch.arange(n * 256, dtype=torch.float32).reshape(n, 256) / (n * 256)
    if target is None:
        target = [1.0] + [0.0] * (actions - 1)
    data = (
        x,
        torch.ones((n, actions), dtype=torch.bool),
        torch.tensor([target] * n, dtype=torch.float32),
        torch.zeros(n, dtype=torch.float32),
    )
    proxy = {
        "class_min": {str(i): 1.0 if i == 0 else 0.0 for i in range(actions)},
        "qstar": 1.0,
        "vstar": 1.0,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    gaps = gap_tensors([proxy] * n, actions)
    return net, data, gaps
