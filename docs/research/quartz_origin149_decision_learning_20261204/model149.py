from checkpoint149 import *
from metrics149 import load, check140 as check, group
import torch, numpy as np, struct, copy
from collections import defaultdict, Counter
from statistics import mean

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
P = read(D / "PLAN149.json")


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


def empirical(q):
    return [
        q[k]
        for k in (
            "best_debug",
            "counts",
            "q_est",
            "evals",
            "visits",
            "empirical_value",
            "empirical",
            "legal_debug",
            "certificate",
            "stop",
        )
    ]


def rowcheck(r):
    b = r["B"]
    ts = r["teachers143"]
    assert set(ts) == {"B", "OS", "OX", "LX", "TL", "CA", "DV", "M0"} and ts["B"] == b
    for q in ts.values():
        check(q)
        assert q["legal_debug"] == b["legal_debug"]
    for a in ("OS", "OX", "LX", "TL", "CA", "DV", "M0"):
        q = ts[a]
        assert empirical(q) == empirical(b), (r["lane"], r["family"], a)
        assert q["paid"]["nodes"] == 0
    assert r["legal"] == b["legal"] and r["legal_debug"] == b["legal_debug"]
    assert len(r["x"]) == 256 and all(math.isfinite(v) for v in r["x"])
    assert all(0 <= a < r["n_actions"] for a in r["legal"])
    for t in r["trajectory142"]:
        check(t["receipt"])
    if r["reference"] is not None:
        check(r["reference"])
        assert r["reference"]["legal_debug"] == r["legal_debug"]
    assert (
        ts["OX"]["expansion145"] == ts["LX"]["expansion145"]
        and ts["OX"]["interior144"] == ts["LX"]["interior144"]
    )
    assert (
        ts["OX"]["facts"] == ts["OS"]["facts"] == ts["LX"]["facts"]
        and ts["OX"]["bounds"] == ts["LX"]["bounds"]
    )
    assert (
        ts["OX"]["encoded_bytes"] == ts["LX"]["encoded_bytes"]
        and ts["OX"]["capture_payload_bytes"] == ts["LX"]["capture_payload_bytes"]
    )
    assert (
        ts["TL"]["expansion145"] == ts["LX"]["expansion145"]
        and ts["TL"]["interior144"] == ts["LX"]["interior144"]
    )
    assert (
        ts["TL"]["facts"] == ts["LX"]["facts"]
        and ts["TL"]["bounds"] == ts["LX"]["bounds"]
    )
    assert (
        ts["TL"]["encoded_bytes"] == ts["LX"]["encoded_bytes"]
        and ts["TL"]["capture_payload_bytes"] == ts["LX"]["capture_payload_bytes"]
    )
    assert (
        ts["CA"]["expansion145"] == ts["TL"]["expansion145"]
        and ts["CA"]["interior144"] == ts["TL"]["interior144"]
    )
    assert (
        ts["CA"]["facts"] == ts["TL"]["facts"]
        and ts["CA"]["bounds"] == ts["TL"]["bounds"]
        and ts["CA"]["encoded_bytes"] == ts["TL"]["encoded_bytes"]
    )
    assert (
        ts["DV"]["expansion145"] == ts["CA"]["expansion145"]
        and ts["DV"]["interior144"] == ts["CA"]["interior144"]
        and ts["DV"]["facts"] == ts["CA"]["facts"]
        and ts["DV"]["bounds"] == ts["CA"]["bounds"]
        and ts["DV"]["encoded_bytes"] == ts["CA"]["encoded_bytes"]
    )
    ex = ts["DV"]["interior144"]
    assert 0 <= len(ex["rows"]) <= 4 and ex["examined"] == ex["skipped"] + len(
        ex["rows"]
    )
    assert (
        ex["skipped"]
        == ex["missing_node"] + ex["missing_visits"] + ex["mismatched_legal"]
    )
    for z in ex["rows"]:
        assert len(z["x"]) == 256 and len(z["legal"]) == len(z["legal_debug"]) == len(
            z["counts"]
        ) == len(z["q_est"]) == len(z["empirical"]) == len(z["support"]) == len(
            z["policy_exact"]
        ) == len(z["child_exact"])
        assert z["n_actions"] == r["n_actions"] and z["player"] == r["player"] * (
            -1
        ) ** len(z["suffix"])
        assert (
            z["value_exact"] in (-1, 0, 1)
            and sum(z["counts"]) > 0
            and len(z["suffix"]) == len(z["suffix_ids"]) > 0
        )
        assert (
            all(math.isfinite(x) for x in z["x"] + z["q_est"])
            and abs(sum(z["empirical"]) - 1) < 1e-5
        )
        assert all(
            abs(x / sum(z["counts"]) - p) < 1e-6
            for x, p in zip(z["counts"], z["empirical"])
        )
        assert (
            abs(
                sum(n * q for n, q in zip(z["counts"], z["q_est"])) / sum(z["counts"])
                - z["value_empirical"]
            )
            < 1e-6
        )
        assert any(z["support"]) and abs(sum(z["policy_exact"]) - 1) < 1e-5
        assert z["support"] == [x == z["value_exact"] for x in z["child_exact"]]
        assert all(x == 0 for x, t in zip(z["policy_exact"], z["support"]) if not t)
    ex = ts["DV"]["expansion145"]
    assert len(ex["pairs"]) <= 4
    assert (
        ex["captures"]
        == ex["invalid"] + ex["exact_available"] + ex["ordinary_available"]
        and ex["captures"] <= b["evals"]
    )
    assert ex["exact_without_visits"] <= ex["exact_available"]
    used = set()
    for pair in ex["pairs"]:
        for tag in ("exact", "ordinary"):
            z = pair[tag]
            assert (
                1 <= z["paid_ordinal"] <= b["evals"]
                and 0 <= z["iteration"] < b["visits"]
            )
            assert z["paid_ordinal"] not in used
            used.add(z["paid_ordinal"])
            assert 1 <= len(z["suffix"]) <= 3 and z["player"] == r["player"] * (
                -1
            ) ** len(z["suffix"])
            assert len(z["x"]) == 256 and z["n_actions"] == r["n_actions"]
            raw = dict(z["raw_policy"])
            assert (
                len(raw)
                == len(z["raw_policy"])
                == len(z["legal_debug"])
                == len(z["legal"])
                == len(z["empirical"])
            )
            assert (
                set(raw) == set(z["legal_debug"])
                and all(math.isfinite(v) and v >= 0 for v in raw.values())
                and abs(sum(z["empirical"]) - 1) < 1e-5
            )
            total = sum(raw.values())
            assert (
                total > 0
                and max(
                    abs(raw[k] / total - v)
                    for k, v in zip(z["legal_debug"], z["empirical"])
                )
                < 1e-6
            )
            assert (
                math.isfinite(z["value_empirical"])
                and abs(z["value_empirical"]) <= 1.000001
            )
            if tag == "exact":
                assert z["value_exact"] in (-1, 0, 1) and any(z["support"])
            else:
                assert (
                    z["value_exact"] is None
                    and z["policy_exact"] is None
                    and not any(z["support"])
                )
        assert pair["same_depth"] == (
            len(pair["exact"]["suffix"]) == len(pair["ordinary"]["suffix"])
        )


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
