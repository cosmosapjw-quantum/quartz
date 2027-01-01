"""Protected empirical root step, no optimizer momentum or validation leakage."""

import torch, math


def rootloss(net, t):
    x, m, y, v, w = t
    z, u = net(x)
    lp = torch.log_softmax(z.masked_fill(~m, -1e9), 1)
    return -(w * (y * lp).sum(1)).sum() / w.sum() + (w * (u - v) ** 2).sum() / w.sum()


def auxloss(net, t):
    x, m, y, v, w = t
    _, u = net(x)
    return (w * (u - v) ** 2).sum() / w.sum()


def dot(a, b):
    return sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b))


def step(net, rt, at, eta, protect):
    params = list(net.parameters())
    r = rootloss(net, rt)
    a = auxloss(net, at)
    gamma = float(at[-1].sum() / rt[-1].sum())
    g = torch.autograd.grad(r, params)
    raw = torch.autograd.grad(a, params, allow_unused=True)
    u = [torch.zeros_like(p) if x is None else x for p, x in zip(params, raw)]
    gg = dot(g, g)
    ga = dot(g, u)
    aa = dot(u, u)
    coeff = min(0.0, ga) / gg if protect and gg > 0.0 else 0.0
    z = [x - coeff * y for x, y in zip(u, g)]
    gz = dot(g, z)
    zz = dot(z, z)
    d = [x + gamma * y for x, y in zip(g, z)]
    if protect:
        assert gz >= -1e-6 * max(1.0, math.sqrt(gg * aa)) and zz <= aa + 1e-6 * max(
            1.0, aa
        )
    with torch.no_grad():
        orig = [p.clone() for p in params]
        for p, x, y in zip(params, orig, g):
            p.copy_(x - eta * y)
        base = float(rootloss(net, rt))
        for p, x, y in zip(params, orig, d):
            p.copy_(x - eta * y)
        trial = float(rootloss(net, rt))
        reject = bool(protect and (not math.isfinite(trial) or trial > base + 1e-7))
        if reject:
            for p, x, y in zip(params, orig, g):
                p.copy_(x - eta * y)
        actual = float(rootloss(net, rt))
    assert all(math.isfinite(x) for x in (base, trial, actual, gg, ga, aa, gz, zz))
    if protect:
        assert actual <= base + 1e-7
    return dict(
        before=float(r.detach()),
        aux=float(a.detach()),
        gamma=gamma,
        gg=gg,
        ga=ga,
        aa=aa,
        gz=gz,
        zz=zz,
        coeff=coeff,
        conflict=ga < 0,
        projected=protect and ga < 0 and gg > 0,
        protected=protect,
        rejected=reject,
        base_loss=base,
        trial_loss=trial,
        actual_loss=actual,
    )


def test():
    torch.manual_seed(146)
    torch.set_num_threads(1)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(4, 5)
            self.v = torch.nn.Linear(4, 1)

        def forward(self, x):
            return self.w(x), self.v(x).tanh().flatten()

    net = Net()
    x = torch.randn(8, 4)
    m = torch.ones(8, 5, dtype=torch.bool)
    y = torch.ones(8, 5) / 5
    v = torch.linspace(-1.0, 1.0, 8)
    w = torch.ones(8)
    r = (x, m, y, v, w)
    a = (x, m, y, -v, w * 0.5)
    logs = [step(net, r, a, 0.08, True) for _ in range(64)]
    assert all(z["actual_loss"] <= z["base_loss"] + 1e-7 for z in logs)
    assert any(z["conflict"] for z in logs)
    print(
        "PASS actual finite-step guard",
        len(logs),
        "conflicts",
        sum(z["conflict"] for z in logs),
        "rejections",
        sum(z["rejected"] for z in logs),
        flush=True,
    )


if __name__ == "__main__":
    test()
