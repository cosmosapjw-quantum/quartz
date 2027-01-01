"""Inner-only scalar auxiliary control, root budget and measured one-shot trial."""

import torch, math, time
from gradient149 import rootloss, auxloss, dot
from trust149 import step147
from historical150 import lookup

GRID = (1.0, 0.5, 0.25, 0.125, 0.0)
TOL = 1e-7


def step150(net, rt, at, it, eta, mode, state, historical=None, guard=None, lane=None):
    st = time.process_time_ns()
    assert mode in ("L", "K", "H2", "M")
    out = step147(net, rt, None, eta, 0.25)
    ps = list(net.parameters())
    base = [p.detach().clone() for p in ps]
    vb = None
    out.update(
        mode=mode,
        inner_before=None,
        inner_after=None,
        slope=None,
        dnorm=None,
        curvature_scale_before=state["curvature"],
        curvature_scale_after=state["curvature"],
        curvature=None,
        observed_curvature=None,
        proposed=0.0,
        rejected=False,
        trials=[],
        inner_gradients=0,
        aux_gradients=0,
        historical_probability=None,
        historical_support=None,
        historical_skip=False,
        decision=None,
        decision_count=0,
        historical=None,
        trial_cpu_ns=0,
    )
    if at is None:
        out["step_cpu_ns"] = time.process_time_ns() - st
        return out
    av = auxloss(net, at)
    a0 = float(av.detach())
    raw = torch.autograd.grad(av, ps, allow_unused=True)
    gamma = float(at[-1].sum() / rt[-1].sum())
    dd = [
        torch.zeros_like(p) if v is None else eta * gamma * v for p, v in zip(ps, raw)
    ]
    vb = rootloss(net, it)
    v0 = float(vb.detach())
    assert math.isfinite(v0)
    out.update(
        aux_before=a0,
        aux_after=a0,
        inner_before=v0,
        inner_after=v0,
        gamma=gamma,
        aux_gradients=1,
    )
    if mode in ("K", "H2", "M"):
        g = torch.autograd.grad(vb, ps)
        s = dot(g, dd)
        dn = dot(dd, dd)
        h = max(1e-8, state["curvature"] * dn)
        alpha = min(1.0, max(0.0, s / h))
        alpha = alpha if alpha >= 1e-8 else 0.0
        out.update(slope=s, dnorm=dn, curvature=h, proposed=alpha, inner_gradients=1)
        alphas = [alpha] if alpha > 0 else []
        if mode == "H2" and alpha > 0:
            gate = lookup(historical, lane, out)
            out.update(
                historical=gate,
                historical_support=gate["support"],
                historical_skip=gate["skip"],
            )
            if gate["skip"]:
                alphas = []
        if mode == "M":
            out["decision_count"] = len(guard.rows)
    else:
        alphas = GRID[:-1]
        out["proposed"] = 1.0
    accepted = False
    base_probs = guard.prob(net) if guard is not None and guard.rows and alphas else []
    trial_start = time.process_time_ns()
    with torch.no_grad():
        for a in alphas:
            for p, b, v in zip(ps, base, dd):
                p.copy_(b - a * v)
            rr = float(rootloss(net, rt))
            aa = float(auxloss(net, at))
            vv = float(rootloss(net, it))
            assert all(math.isfinite(x) for x in (rr, aa, vv))
            ok = (
                rr <= out["base_loss"] + out["budget"] + TOL
                and aa <= a0 + TOL
                and vv <= v0 + TOL
            )
            if mode == "M" and guard.rows:
                out["decision"] = guard.compare(base_probs, guard.prob(net))
                ok = ok and out["decision"]["upper"] <= TOL
            out["trials"].append([a, rr, aa, vv, ok])
            if mode in ("K", "H2", "M"):
                obs = 2 * (vv - v0 + a * out["slope"]) / (a * a)
                if out["dnorm"] > 1e-20:
                    scale = min(1e3, max(1e-3, obs / out["dnorm"]))
                    state["curvature"] = 0.5 * state["curvature"] + 0.5 * scale
                out.update(
                    observed_curvature=obs, curvature_scale_after=state["curvature"]
                )
            if ok:
                out.update(aux_scale=a, actual_loss=rr, aux_after=aa, inner_after=vv)
                accepted = True
                break
        if not accepted:
            for p, b in zip(ps, base):
                p.copy_(b)
            out["rejected"] = bool(alphas)
    assert (
        out["actual_loss"] <= out["base_loss"] + out["budget"] + TOL
        and out["actual_loss"] <= out["before"] + 2 * TOL
    )
    assert out["aux_after"] <= a0 + TOL and out["inner_after"] <= v0 + TOL
    out["trial_cpu_ns"] = time.process_time_ns() - trial_start if alphas else 0
    out["step_cpu_ns"] = time.process_time_ns() - st
    return out


def test():
    torch.manual_seed(148)
    torch.set_num_threads(1)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(3, 4)
            self.v = torch.nn.Linear(3, 1)

        def forward(self, x):
            return self.w(x), self.v(x).tanh().flatten()

    import copy

    x = torch.randn(12, 3)
    m = torch.ones(12, 4, dtype=torch.bool)
    p = torch.ones(12, 4) / 4
    v = torch.linspace(-1, 1, 12)
    w = torch.ones(12)
    r = (x, m, p, v, w)
    a = (x, m, p, -v, w * 0.5)
    i = (x.flip(0), m, p, -v, w)
    init = Net()
    for mode in ("L", "K"):
        net = copy.deepcopy(init)
        state = {"curvature": 1.0}
        z = [step150(net, r, a, i, 0.08, mode, state) for _ in range(32)]
        assert all(
            q["actual_loss"] <= q["before"] + 2 * TOL
            and q["inner_after"] <= q["inner_before"] + TOL
            for q in z
        )
        if mode in ("K", "H2", "M"):
            assert all(len(q["trials"]) <= 1 for q in z)
        print(
            "VALUE_TEST",
            mode,
            sum(q["aux_scale"] > 0 for q in z),
            sum(len(q["trials"]) for q in z),
            flush=True,
        )


if __name__ == "__main__":
    test()
