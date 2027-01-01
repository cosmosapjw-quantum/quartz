from checkpoint142 import *
from metrics142 import load, check140 as check, group
import torch, numpy as np, struct, copy
from collections import defaultdict, Counter
from statistics import mean

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
P = read(D / "PLAN142.json")


def corrected(p, bs):
    n = len(p)
    i = next(
        (
            i
            for i, (l, u) in enumerate(bs)
            if l >= max([-1] + [v for j, (_, v) in enumerate(bs) if j != i])
        ),
        None,
    )
    if i is not None:
        return [float(j == i) for j in range(n)]
    lo = max(l for l, u in bs)
    i = next(i for i, (l, u) in enumerate(bs) if l == lo)
    q = p.copy()
    for j, (l, u) in enumerate(bs):
        if u < lo:
            q[i] += q[j]
            q[j] = 0.0
    return q


def rowcheck(r):
    b, j, k = r["B"], r["J"], r["K"]
    check(b)
    check(j)
    check(k)
    assert b["legal_debug"] == k["legal_debug"]
    alias = r["teacher_alias142"]
    assert alias == b["certificate"]
    assert r["teacher_debit142"] == b["evals"] + (0 if alias else j["evals"])
    assert r["matched142"] == (k["evals"] == r["teacher_debit142"])
    if alias:
        assert b == j == k
    else:
        assert (
            k["arm"] == "K"
            and k["target142"] == r["teacher_debit142"]
            and k["evals"] <= r["teacher_debit142"]
        )
    for t in r["trajectory142"]:
        check(t["receipt"])
    assert (
        r["legal"] == b["legal"] == j["legal"]
        and r["legal_debug"] == b["legal_debug"] == j["legal_debug"]
    )
    assert len(r["x"]) == 256 and all(math.isfinite(v) for v in r["x"])
    assert all(0 <= a < r["n_actions"] for a in r["legal"])
    assert np.allclose(r["p"], b["empirical"], rtol=0, atol=1e-7)
    assert np.allclose(r["q"], corrected(r["p"], j["bounds"]), rtol=0, atol=1e-6)
    lo = max(x[0] for x in j["bounds"])
    hi = max(x[1] for x in j["bounds"])
    assert (
        abs(r["value_b"] - b["empirical_value"]) < 1e-6
        and abs(r["value_q"] - (lo if lo == hi else r["value_b"])) < 1e-6
    )
    if r["reference"] is not None:
        check(r["reference"])
        assert r["reference"]["legal_debug"] == r["legal_debug"]


def key(r):
    return tuple(np.asarray(r["x"], dtype=np.float32))


def tensors(rs, arm, reference=False):
    n = rs[0]["n_actions"]
    x = torch.tensor([r["x"] for r in rs], dtype=torch.float32)
    mask = torch.zeros(len(rs), n, dtype=torch.bool)
    y = torch.zeros(len(rs), n)
    v = []
    for i, r in enumerate(rs):
        assert r["n_actions"] == n
        p = r["reference"]["empirical"] if reference else r["p" if arm == "B" else "q"]
        for a, z in zip(r["legal"], p):
            mask[i, a] = True
            y[i, a] += z
        v.append(
            r["reference"]["empirical_value"]
            if reference
            else r["value_b" if arm == "B" else "value_q"]
        )
    assert torch.allclose(y.sum(1), torch.ones(len(rs)), atol=1e-6)
    return x, mask, y, torch.tensor(v, dtype=torch.float32)


class Net(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.hidden = torch.nn.Linear(256, 32)
        self.policy = torch.nn.Linear(32, n)
        self.value = torch.nn.Linear(32, 1)

    def forward(self, x):
        h = torch.relu(self.hidden(x))
        return self.policy(h), torch.tanh(self.value(h)).squeeze(-1)


def loss(net, t):
    x, m, y, v = t
    z, u = net(x)
    lp = torch.log_softmax(z.masked_fill(~m, -1e9), 1)
    ce = -(y * lp).sum(1).mean()
    mse = ((u - v) ** 2).mean()
    return ce + mse, ce, mse


def weights(net):
    return [
        net.hidden.weight,
        net.hidden.bias,
        net.policy.weight,
        net.policy.bias,
        net.value.weight,
        net.value.bias,
    ]


def bytes_net(net, n):
    return (
        b"QZ139MLP"
        + struct.pack("<III", 256, 32, n)
        + b"".join(
            w.detach().cpu().numpy().astype("<f4").tobytes() for w in weights(net)
        )
    )


def load_net(path, n):
    raw = path.read_bytes()
    assert raw[:8] == b"QZ139MLP" and struct.unpack("<III", raw[8:20]) == (256, 32, n)
    data = np.frombuffer(raw[20:], dtype="<f4")
    net = Net(n)
    i = 0
    with torch.no_grad():
        for w in weights(net):
            k = w.numel()
            w.copy_(torch.from_numpy(data[i : i + k].copy().reshape(tuple(w.shape))))
            i += k
    assert i == len(data)
    return net


def metrics(net, t):
    with torch.no_grad():
        loss0, ce, mse = loss(net, t)
        return dict(loss=float(loss0), ce=float(ce), mse=float(mse))
