"""Stable empirical root step, finite exact auxiliary learning budget.
No outer calibration/test labels used in gradients or step acceptance."""

import torch, math
from gradient148 import rootloss, auxloss

GRID = (1.0, 0.5, 0.25, 0.125, 0.0)
TOL = 1e-7


def step147(net, rt, at, eta, rho):
    ps = list(net.parameters())
    r = rootloss(net, rt)
    before = float(r.detach())
    g = torch.autograd.grad(r, ps)
    orig = [p.detach().clone() for p in ps]
    root_trials = []
    with torch.no_grad():
        for m in GRID:
            for p, x, y in zip(ps, orig, g):
                p.copy_(x - eta * m * y)
            value = float(rootloss(net, rt))
            assert math.isfinite(value)
            root_trials.append([m, value])
            if value <= before + TOL:
                break
        base = [p.detach().clone() for p in ps]
    base_r = value
    gain = max(0.0, before - base_r)
    budget = rho * gain
    out = dict(
        before=before,
        root_trials=root_trials,
        root_scale=m,
        base_loss=base_r,
        root_gain=gain,
        budget=budget,
        rho=rho,
        aux_trials=[],
        aux_scale=0.0,
        aux_before=None,
        aux_after=None,
        gamma=0.0,
        ga=None,
        gg=None,
        aa=None,
        actual_loss=base_r,
    )
    if at is not None:
        a = auxloss(net, at)
        a0 = float(a.detach())
        ga0 = torch.autograd.grad(a, ps, allow_unused=True)
        av = [torch.zeros_like(p) if v is None else v for p, v in zip(ps, ga0)]
        gamma = float(at[-1].sum() / rt[-1].sum())
        # At theta_B, raw auxiliary gradient is a descent direction for A.
        with torch.no_grad():
            for m in GRID:
                for p, x, v in zip(ps, base, av):
                    p.copy_(x - eta * gamma * m * v)
                rr = float(rootloss(net, rt))
                aa = float(auxloss(net, at))
                assert math.isfinite(rr) and math.isfinite(aa)
                out["aux_trials"].append([m, rr, aa])
                if rr <= base_r + budget + TOL and aa <= a0 + TOL:
                    break
        out.update(
            aux_scale=m, aux_before=a0, aux_after=aa, gamma=gamma, actual_loss=rr
        )
    assert (
        out["actual_loss"] <= base_r + budget + TOL
        and out["actual_loss"] <= before + TOL * 2
    )
    assert out["aux_after"] is None or out["aux_after"] <= out["aux_before"] + TOL
    return out


def test():
    torch.manual_seed(147)
    torch.set_num_threads(1)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(3, 4)
            self.v = torch.nn.Linear(3, 1)

        def forward(self, x):
            return self.w(x), self.v(x).tanh().flatten()

    x = torch.randn(12, 3)
    mask = torch.ones(12, 4, dtype=torch.bool)
    p = torch.ones(12, 4) / 4
    v = torch.linspace(-1, 1, 12)
    w = torch.ones(12)
    r = (x, mask, p, v, w)
    a = (x, mask, p, -v, w * 0.5)
    import copy

    base = Net()
    out = {}
    for rho in (0.0, 0.25):
        net = copy.deepcopy(base)
        logs = [step147(net, r, a, 0.08, rho) for _ in range(32)]
        assert all(z["actual_loss"] <= z["base_loss"] + z["budget"] + TOL for z in logs)
        out[str(rho)] = dict(
            accepted=sum(z["aux_scale"] > 0 for z in logs),
            partial=sum(0 < z["aux_scale"] < 1 for z in logs),
            root_trials=sum(len(z["root_trials"]) for z in logs),
            aux_trials=sum(len(z["aux_trials"]) for z in logs),
        )
    print("PASS actual stable root and auxiliary trust trials", out)


if __name__ == "__main__":
    test()
