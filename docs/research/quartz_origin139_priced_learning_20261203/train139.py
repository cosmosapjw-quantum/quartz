from checkpoint139 import *
from metrics139 import load, check, group
import torch, numpy as np, struct, copy
from collections import defaultdict, Counter
from statistics import mean

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
P = read(D / "PLAN139.json")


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
    b, j = r["B"], r["J"]
    check(b)
    check(j)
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


def train():
    rows, m = load("train")
    by = defaultdict(list)
    for r in rows:
        rowcheck(r)
        assert r["reference"] is None
        by[r["lane"]].append(r)
    out = {}
    models = {}
    for lane, rs in sorted(by.items()):
        assert len(rs) == 32
        n = rs[0]["n_actions"]
        seen = set()
        unique = []
        for r in rs:
            k = key(r)
            if k in seen:
                continue
            seen.add(k)
            unique.append(r)
        rs = unique
        stats = dict(
            rows=len(rs),
            duplicate_rows=32 - len(rs),
            n_actions=n,
            policy_changed=sum(
                not np.allclose(r["p"], r["q"], rtol=0, atol=1e-6) for r in rs
            ),
            value_changed=sum(abs(r["value_b"] - r["value_q"]) > 1e-6 for r in rs),
            target_l1=sum(sum(abs(a - b) for a, b in zip(r["p"], r["q"])) for r in rs),
            teacher_evals={a: sum(r[a]["evals"] for r in rs) for a in ("B", "J")},
            teacher_paid=sum(r["J"]["paid"]["nodes"] for r in rs),
            seeds={},
        )
        for seed in P["optimizer_seeds"]:
            torch.manual_seed(seed)
            init = Net(n)
            ini = hashlib.sha256(bytes_net(init, n)).hexdigest()
            directory = RUN / "models" / lane / str(seed)
            directory.mkdir(parents=True, exist_ok=False)
            res = {}
            for a in ("B", "Q"):
                net = copy.deepcopy(init)
                assert hashlib.sha256(bytes_net(net, n)).hexdigest() == ini
                t = tensors(rs, a)
                opt = torch.optim.Adam(net.parameters(), lr=P["lr"])
                curve = [metrics(net, t)]
                for epoch in range(P["epochs"]):
                    opt.zero_grad(set_to_none=True)
                    v, _, _ = loss(net, t)
                    assert torch.isfinite(v)
                    v.backward()
                    opt.step()
                    if (epoch + 1) % 8 == 0:
                        curve.append(metrics(net, t))
                path = directory / (a + ".bin")
                path.write_bytes(bytes_net(net, n))
                checknet = load_net(path, n)
                assert bytes_net(checknet, n) == path.read_bytes()
                models[str(path.relative_to(RUN))] = sha(path)
                res[a] = dict(
                    init_sha=ini,
                    model_sha=sha(path),
                    params=sum(w.numel() for w in net.parameters()),
                    curve=curve,
                    steps=P["epochs"],
                    bytes=path.stat().st_size,
                )
            stats["seeds"][str(seed)] = res
        out[lane] = stats
        print(
            "TRAIN",
            lane,
            len(rs),
            stats["policy_changed"],
            stats["value_changed"],
            flush=True,
        )
    write(
        D / "TRAIN139.json",
        dict(
            lanes=out,
            model_hashes=models,
            torch=torch.__version__,
            device="cpu",
            scope="actual matched supervised policy/value training, not end-to-end selfplay",
            failed={
                x["lane"]: x["status"] for x in m["results"] if x["status"] != "PASS"
            },
        ),
    )
    write(
        D / "FREEZE139.json",
        dict(
            binary_sha=sha(RUN / "mcts_demo139"),
            selection_sha=sha(D / "SELECTION139.json"),
            train_sha=sha(D / "TRAIN139.json"),
            model_hashes=models,
            scope="frozen before test/holdout generation",
        ),
    )
    print(
        "TRAINED",
        len(models),
        "models",
        sum(z["rows"] for z in out.values()),
        "unique roots",
        flush=True,
    )


def validate():
    tr, _ = load("train")
    te, _ = load("test")
    nr, _ = load("neural")
    by = defaultdict(list)
    seen = defaultdict(set)
    for r in tr:
        seen[r["lane"]].add(key(r))
    for r in te:
        rowcheck(r)
        by[r["lane"]].append(r)
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    out = {}
    parity = 0
    for lane, rr in sorted(by.items()):
        rs = [r for r in rr if key(r) not in seen[lane]]
        assert rs
        n = rs[0]["n_actions"]
        t = tensors(rs, "B", True)
        st = dict(test=len(rs), excluded=len(rr) - len(rs), seeds={})
        for seed in P["optimizer_seeds"]:
            res = {}
            for a in ("B", "Q"):
                path = RUN / "models" / lane / str(seed) / (a + ".bin")
                net = load_net(path, n)
                m = metrics(net, t)
                best = 0
                prior_match = 0
                calls = 0
                with torch.no_grad():
                    z, v = net(t[0])
                    prob = torch.softmax(z.masked_fill(~t[1], -1e9), 1)
                    for i, r in enumerate(rs):
                        u = nmap[lane, seed, r["family"]]
                        assert u["history"] == r["history"] and u["legal"] == r["legal"]
                        pred = u["arms"][a]
                        check(pred["search"])
                        c = Counter(r["legal"])
                        p = [float(prob[i, j]) / c[j] for j in r["legal"]]
                        assert np.allclose(p, pred["prior"], rtol=1e-4, atol=2e-6), (
                            lane,
                            seed,
                            r["family"],
                            a,
                            max(abs(x - y) for x, y in zip(p, pred["prior"])),
                        )
                        assert abs(float(v[i]) - pred["value"]) < 2e-5
                        parity += 1
                        prior_match += (
                            r["legal_debug"][int(np.argmax(p))]
                            == r["reference"]["best_debug"]
                        )
                        best += (
                            pred["search"]["best_debug"] == r["reference"]["best_debug"]
                        )
                        calls += pred["search"]["evals"]
                m.update(prior_top1=prior_match, search_top1=best, search_evals=calls)
                res[a] = m
            st["seeds"][str(seed)] = res
        out[lane] = st
    write(
        D / "VALIDATE139.json",
        dict(
            lanes=out,
            inference_parity=parity,
            scope="B128 proxy heldout policy/value distillation loss; native neural forward and 32-visit search; exact/external labels separate",
        ),
    )
    print(
        "VALIDATE",
        len(out),
        sum(v["test"] for v in out.values()),
        "parity",
        parity,
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        validate()
