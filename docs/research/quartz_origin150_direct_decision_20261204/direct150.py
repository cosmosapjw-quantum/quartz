"""Actual direct fixed-state decision gradient; guarded fit and inner changes."""

import torch, math, time
from collections import Counter
from trust149 import step147
from gradient149 import rootloss, auxloss

TOL = 1e-7
GRID = (1.0, 0.5, 0.25, 0.125)


def info(bs):
    return max(a for a, b in bs) > min(b for a, b in bs)


def oracle(r, lane):
    from external150 import replay, pyspiel, minimax, c4

    bs = [list(z) for z in r["teachers143"]["LE"]["bounds"]]
    old = [z.copy() for z in bs]
    game = {
        "tictactoe": "tic_tac_toe",
        "hex5": "hex(board_size=5,swap=False)",
        "gravity_connect4": "connect_four",
    }.get(lane)
    source = "native sound intervals"
    raw = None
    err = None
    ns = 0
    if game:
        s = replay(pyspiel.load_game(game), r["history"])
        assert list(s.legal_actions()) == r["legal"]
        st = time.monotonic_ns()
        if lane == "tictactoe" or lane == "hex5" and len(s.legal_actions()) <= 6:
            bs = [[int(v)] * 2 for v in minimax(s)]
            source = "OpenSpiel exact"
        elif lane == "gravity_connect4" and len(r["history"]) >= 28:
            try:
                raw = c4(r)
                assert raw["status"] == "OK"
                bs = [[raw["values"][str(a)]] * 2 for a in r["legal"]]
                source = "Pons exact"
            except Exception as ex:
                err = repr(ex)[:1000]
                raw = None
        ns = time.monotonic_ns() - st
    assert all(a <= u <= v <= b for (a, b), (u, v) in zip(old, bs))
    return dict(
        family=r["family"],
        history=r["history"],
        legal=r["legal"],
        x=r["x"],
        bounds=bs,
        source=source,
        native_bounds=old,
        reference_wall_ns=ns,
        error=err,
        external=raw,
        weight=1.0,
        kind="root",
    )


def aux_rows(aux, fam, beta):
    out = []
    for r, p in aux:
        z = p["exact"]
        y = z["value_exact"]
        bs = [[v, v] if v is not None else [-1, y] for v in z["child_exact"]]
        assert max(v[1] for v in bs) == y
        out.append(
            dict(
                family=r["family"],
                history=r["history"] + z["suffix_ids"],
                legal=z["legal"],
                x=z["x"],
                bounds=bs,
                weight=beta / fam[r["family"]],
                source="verified exact internal state",
                kind="aux",
            )
        )
    return out


class Batch:
    def __init__(self, rows, n):
        # All legal typed moves sharing an output logit receive uniform conditional mass.
        self.rows = []
        self.groups = []
        for r in rows:
            ids = sorted(set(r["legal"]))
            cs = Counter(r["legal"])
            L = [
                sum(l for (l, u), m in zip(r["bounds"], r["legal"]) if m == i) / cs[i]
                for i in ids
            ]
            U = [
                sum(u for (l, u), m in zip(r["bounds"], r["legal"]) if m == i) / cs[i]
                for i in ids
            ]
            if info(list(zip(L, U))):
                self.rows.append(r)
                self.groups.append((ids, L, U))
        self.x = torch.tensor([r["x"] for r in self.rows], dtype=torch.float32).reshape(
            -1, 256
        )
        self.mask = torch.zeros(len(self.rows), n, dtype=torch.bool)
        self.lo = torch.zeros(len(self.rows), n)
        self.hi = self.lo.clone()
        self.w = torch.tensor([r["weight"] for r in self.rows], dtype=torch.float32)
        self.exact = []
        for i, (ids, l, u) in enumerate(self.groups):
            self.mask[i, ids] = True
            self.lo[i, ids] = torch.tensor(l, dtype=torch.float32)
            self.hi[i, ids] = torch.tensor(u, dtype=torch.float32)
            self.exact.append(l == u)
        self.exact = torch.tensor(self.exact, dtype=torch.bool)

    def __len__(self):
        return len(self.rows)

    def probs(self, net):
        z, _ = net(self.x)
        return torch.softmax(z.masked_fill(~self.mask, -1e9), 1)

    def target(self, p, mode):
        q = p.detach().clone()
        for i, (ids, l, u) in enumerate(self.groups):
            if self.exact[i]:
                if mode == "DT":
                    q[i] *= torch.exp(math.log(2.0) * self.lo[i])
                    q[i] /= q[i].sum()
            else:
                j = max(range(len(ids)), key=lambda j: l[j])
                b = ids[j]
                for k, m in enumerate(ids):
                    if u[k] < l[j]:
                        delta = 0.5 * float(p[i, m].detach())
                        q[i, m] -= delta
                        q[i, b] += delta
        return q

    def objective(self, p, q, mode):
        ce = -(q * torch.log(p.clamp_min(1e-30))).sum(1)
        v = -(p * self.lo).sum(1)
        if mode == "DT":
            x = ce
        else:
            x = torch.where(self.exact, v, ce)
        return (x * self.w).sum() / self.w.sum()

    def delta(self, p, q):
        d = p.double() - q.double()
        a = torch.where(d >= 0, self.hi.double(), self.lo.double())
        b = torch.where(d >= 0, self.lo.double(), self.hi.double())
        up = (d * a).sum(1)
        lo = (d * b).sum(1)
        w = self.w.double()
        return dict(
            n=len(self),
            upper=float((w * up).sum() / w.sum()),
            lower=float((w * lo).sum() / w.sum()),
            delta=[
                [float(d[i, k]) for k in ids]
                for i, (ids, _, _) in enumerate(self.groups)
            ],
        )

    def describe(self):
        return [
            dict(
                kind=r["kind"],
                family=r["family"],
                history=r["history"],
                source=r["source"],
                ids=ids,
                lower=l,
                upper=u,
                weight=r["weight"],
            )
            for r, (ids, l, u) in zip(self.rows, self.groups)
        ]


def direct_step(net, rt, at, it, eta, mode, fit, inner):
    start = time.process_time_ns()
    out = step147(net, rt, None, eta, 0.25)
    out.update(
        mode=mode,
        fit_rows=len(fit),
        inner_rows=len(inner),
        scale=0.0,
        trials=[],
        objective_before=None,
        objective_after=None,
        aux_before=None,
        aux_after=None,
        gradient_norm=0.0,
        step_cpu_ns=0,
        trial_cpu_ns=0,
    )
    if not len(fit):
        out["step_cpu_ns"] = time.process_time_ns() - start
        return out
    ps = list(net.parameters())
    base = [p.detach().clone() for p in ps]
    p = fit.probs(net)
    q = fit.target(p, mode)
    val = fit.objective(p, q, mode)
    a0 = float(val.detach())
    out["objective_before"] = a0
    out["objective_after"] = a0
    g = torch.autograd.grad(val, ps, allow_unused=True)
    g = [torch.zeros_like(p) if x is None else x for p, x in zip(ps, g)]
    av = None
    if mode == "DX" and at is not None:
        a = auxloss(net, at)
        av = float(a.detach())
        ga = torch.autograd.grad(a, ps, allow_unused=True)
        gamma = float(at[-1].sum() / rt[-1].sum())
        g = [x if y is None else x + gamma * y for x, y in zip(g, ga)]
        out.update(aux_before=av, aux_after=av, gamma=gamma)
    out["gradient_norm"] = math.sqrt(sum(float(x.double().square().sum()) for x in g))
    p0 = p.detach()
    with torch.no_grad():
        i0 = inner.probs(net) if len(inner) else None
    t = time.process_time_ns()
    with torch.no_grad():
        for alpha in GRID:
            for p, b, d in zip(ps, base, g):
                p.copy_(b - eta * alpha * d)
            p = fit.probs(net)
            new = float(fit.objective(p, q, mode))
            rr = float(rootloss(net, rt))
            a1 = float(auxloss(net, at)) if av is not None else None
            bd = fit.delta(p0, p)
            di = inner.delta(i0, inner.probs(net)) if len(inner) else None
            ok = (
                rr <= out["base_loss"] + out["budget"] + TOL
                and new <= a0 + TOL
                and bd["upper"] <= TOL
                and (di is None or di["upper"] <= TOL)
                and (a1 is None or a1 <= av + TOL)
            )
            out["trials"].append(
                dict(
                    alpha=alpha, root=rr, objective=new, aux=a1, fit=bd, inner=di, ok=ok
                )
            )
            if ok:
                out.update(
                    scale=alpha, actual_loss=rr, objective_after=new, aux_after=a1
                )
                break
        else:
            for p, b in zip(ps, base):
                p.copy_(b)
    out["trial_cpu_ns"] = time.process_time_ns() - t
    out["step_cpu_ns"] = time.process_time_ns() - start
    assert out["actual_loss"] <= out["before"] - 0.75 * out["root_gain"] + 2 * TOL
    return out


def test():
    # Fixed exact two-action result, partial sound transfer and alias split.
    r = dict(
        kind="root",
        family=1,
        history=[],
        source="fixture",
        legal=[0, 1],
        x=[0.0] * 256,
        bounds=[[1, 1], [-1, -1]],
        weight=1.0,
    )
    from model149 import Net

    torch.manual_seed(150)
    n = Net(2)
    x = Batch([r], 2)
    p = x.probs(n)
    q = x.target(p, "DT")
    assert float(q[0, 0]) > float(p[0, 0]) and x.delta(p.detach(), q)["upper"] < 0
    v = x.objective(p, q, "DG")
    g = torch.autograd.grad(v, list(n.parameters()), allow_unused=True)
    assert any(t is not None and torch.count_nonzero(t) for t in g)
    r["bounds"] = [[1, 1], [-1, 0]]
    b = Batch([r], 2)
    q = b.target(p, "DG")
    assert b.delta(p.detach(), q)["upper"] < 0
    print("PASS direct exact and partial finite fixtures", flush=True)


if __name__ == "__main__":
    test()
