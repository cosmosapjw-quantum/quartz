from model142 import *
import time, shutil
from collections import defaultdict

P = read(D / "PLAN142.json")


def mixed(r, arm, eps):
    p = r["p"]
    q = r["q"]
    vb = r["value_b"]
    vq = r["value_q"]
    if arm == "K":
        return r["K"]["empirical"], r["K"]["empirical_value"], 0.0
    if arm in ("B", "W0"):
        return p, vb, 0.0
    if arm in ("A25", "A50", "A100", "W50"):
        a = {"A25": 0.25, "A50": 0.5, "A100": 1.0, "W50": 0.5}[arm]
        z = (
            p
            if np.allclose(p, q, rtol=0, atol=1e-7)
            else [(1 - a) * x + a * y for x, y in zip(p, q)]
        )
        return z, vb if abs(vb - vq) <= 1e-7 else (1 - a) * vb + a * vq, 0.0
    assert arm in ("D", "DP", "DV")
    d = [y - x for x, y in zip(p, q)]
    tv = 0.5 * sum(abs(t) for t in d)
    g = sum(t * (l if t >= 0 else u) for t, (l, u) in zip(d, r["J"]["bounds"]))
    a = min(0.5, 0.125 / tv) if tv > 1e-7 and g > 1e-8 else 0.0
    av = a if a else 0.25
    z = [x + a * t for x, t in zip(p, d)] if a and arm != "DV" else p
    val = vb + av * (vq - vb) if arm != "DP" and abs(vb - vq) > 1e-7 else vb
    return z, val, g


def changed(r):
    return (
        not np.allclose(r["p"], r["q"], rtol=0, atol=1e-6)
        or abs(r["value_b"] - r["value_q"]) > 1e-6
    )


def unique(rs, seen=None):
    seen = set() if seen is None else set(seen)
    out = []
    for r in rs:
        k = key(r)
        if k not in seen:
            out.append(r)
            seen.add(k)
    return out


def bundle(rs, arm, eps, ref=False):
    if ref:
        t = tensors(rs, "B", True)
        return (*t, torch.ones(len(rs)))
    n = rs[0]["n_actions"]
    x = torch.tensor([r["x"] for r in rs], dtype=torch.float32)
    mask = torch.zeros(len(rs), n, dtype=torch.bool)
    y = torch.zeros(len(rs), n)
    v = []
    w = []
    for i, r in enumerate(rs):
        z, u, _ = mixed(r, arm, eps)
        for k, t in zip(r["legal"], z):
            mask[i, k] = True
            y[i, k] += t
        v.append(u)
        w.append(1 + 3 * int(changed(r)) if arm in ("W0", "W50") else 1)
    assert torch.allclose(y.sum(1), torch.ones(len(rs)), atol=1e-6)
    return (
        x,
        mask,
        y,
        torch.tensor(v, dtype=torch.float32),
        torch.tensor(w, dtype=torch.float32),
    )


def loss140(net, t):
    x, m, y, v, w = t
    z, u = net(x)
    lp = torch.log_softmax(z.masked_fill(~m, -1e9), 1)
    ce = -(w * (y * lp).sum(1)).sum() / w.sum()
    mse = (w * (u - v) ** 2).sum() / w.sum()
    return ce + mse, ce, mse


def measure(net, t):
    with torch.no_grad():
        a, b, c = loss140(net, t)
        return dict(loss=float(a), ce=float(b), mse=float(c))


def getrows(split):
    rs, man = load(split)
    assert len(man["results"]) == 23 and all(
        x["status"] == "PASS" for x in man["results"]
    ), man
    by = defaultdict(list)
    for r in rs:
        rowcheck(r)
        by[r["lane"]].append(r)
    return by


def train():
    tr = getrows("train")
    cal = getrows("calibration")
    eps = {}
    assert set(tr) == set(cal) == set(P["lanes"])
    out = {}
    models = {}
    choices = {}
    for lane, rows in sorted(tr.items()):
        assert len(rows) == 64
        n = rows[0]["n_actions"]
        rs = unique([r for r in rows if r["matched142"]])
        assert rs
        cr = unique(cal[lane], {key(r) for r in rows})
        assert cr and len(cal[lane]) == 24
        ep = 0.0
        ct = bundle(cr, "B", ep, True)
        stats = dict(
            rows=len(rs),
            unmatched=sum(not r["matched142"] for r in rows),
            duplicate_rows=len(rows) - len(rs) - sum(not r["matched142"] for r in rows),
            onpolicy_roots=sum(bool(r["trajectory142"]) for r in rs),
            trajectory_calls=sum(
                x["receipt"]["evals"] for r in rs for x in r["trajectory142"]
            ),
            calibration=len(cr),
            calibration_excluded=24 - len(cr),
            n_actions=n,
            eps=ep,
            exact_policy_changes=sum(
                not np.allclose(r["p"], r["q"], rtol=0, atol=1e-6) for r in rs
            ),
            exact_value_changes=sum(
                abs(r["value_b"] - r["value_q"]) > 1e-6 for r in rs
            ),
            teacher={
                k: {
                    j: sum(r[k][j] for r in rs if k != "J" or not r["teacher_alias142"])
                    for j in ("evals", "wall_ns", "thread_cpu_ns", "child_cpu_ns")
                }
                for k in ("B", "J", "K")
            },
            targets={},
            seeds={},
        )
        for a in P["arms"]:
            zz = [mixed(r, a, ep) for r in rs]
            stats["targets"][a] = dict(
                policy=sum(
                    not np.allclose(r["p"], z, rtol=0, atol=1e-6)
                    for r, (z, v, lb) in zip(rs, zz)
                ),
                value=sum(
                    abs(r["value_b"] - v) > 1e-6 for r, (z, v, lb) in zip(rs, zz)
                ),
                l1=sum(
                    sum(abs(x - y) for x, y in zip(r["p"], z))
                    for r, (z, v, lb) in zip(rs, zz)
                ),
                positive_gain_lower=sum(lb > 1e-8 for z, v, lb in zz),
            )
        for seed in P["optimizer_seeds"]:
            torch.manual_seed(seed)
            init = Net(n)
            ini = hashlib.sha256(bytes_net(init, n)).hexdigest()
            dir = RUN / "models" / lane / str(seed)
            dir.mkdir(parents=True, exist_ok=False)
            st0 = {}
            for a in P["arms"]:
                net = copy.deepcopy(init)
                assert sha_bytes(bytes_net(net, n)) == ini
                t = bundle(rs, a, ep)
                op = torch.optim.Adam(net.parameters(), lr=P["lr"])
                curve = [measure(net, t)]
                wall = time.perf_counter_ns()
                cpu = time.process_time_ns()
                for i in range(P["epochs"]):
                    op.zero_grad(set_to_none=True)
                    z, _, _ = loss140(net, t)
                    assert torch.isfinite(z)
                    z.backward()
                    op.step()
                    if (i + 1) % 8 == 0:
                        curve.append(measure(net, t))
                wall = time.perf_counter_ns() - wall
                cpu = time.process_time_ns() - cpu
                path = dir / (a + ".bin")
                path.write_bytes(bytes_net(net, n))
                assert bytes_net(load_net(path, n), n) == path.read_bytes()
                models[str(path.relative_to(RUN))] = sha(path)
                st0[a] = dict(
                    init_sha=ini,
                    model_sha=sha(path),
                    steps=P["epochs"],
                    curve=curve,
                    calibration=measure(net, ct),
                    train_wall_ns=wall,
                    train_cpu_ns=cpu,
                    params=sum(w.numel() for w in net.parameters()),
                )
            stats["seeds"][str(seed)] = st0
        diffs = {
            a: [
                (z["K"]["calibration"]["loss"] - z[a]["calibration"]["loss"])
                / z["K"]["calibration"]["loss"]
                for z in stats["seeds"].values()
            ]
            for a in P["eligible"]
        }
        good = [a for a, v in diffs.items() if min(v) >= 0.01]
        selected = max(good, key=lambda a: mean(diffs[a])) if good else "K"
        choices[lane] = dict(choice=selected, gains=diffs)
        for seed in P["optimizer_seeds"]:
            dir = RUN / "models" / lane / str(seed)
            p = dir / "Q.bin"
            shutil.copy2(dir / (selected + ".bin"), p)
            models[str(p.relative_to(RUN))] = sha(p)
        out[lane] = stats
        print(
            "TRAIN",
            lane,
            len(rs),
            len(cr),
            selected,
            {a: z["policy"] for a, z in stats["targets"].items()},
            flush=True,
        )
    write(
        D / "TRAIN142.json",
        dict(
            lanes=out,
            model_hashes=models,
            torch=torch.__version__,
            device="cpu",
            scope="actual matched evaluator-call teacher generation on retained rows; same shared state trajectories and optimizer updates; CPU/wall not equalized",
        ),
    )
    write(
        D / "SELECTION142.json",
        dict(
            lanes=choices,
            scope="calibration only natural model selection; both seeds >=1% B256 independent-rollout-stream proxy loss reduction; W0/W50 excluded from selector",
        ),
    )
    write(
        D / "FREEZE142.json",
        dict(
            binary_sha=sha(RUN / "mcts_demo142"),
            model_hashes=models,
            sources={
                n: sha(D / (n + ".json"))
                for n in (
                    "TRAIN142",
                    "SELECTION142",
                    "STOP142",
                    "A1SELECT142",
                    "A1OPEN142",
                )
            },
            scope="frozen before test generation",
        ),
    )
    print(
        "TRAINED",
        len(models),
        "paths",
        sum(z["rows"] for z in out.values()),
        "unique roots",
        flush=True,
    )


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def validate():
    tr = getrows("train")
    cal = getrows("calibration")
    te = getrows("test")
    nr, _ = load("neural")
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    eps = {}
    sel = read(D / "SELECTION142.json")["lanes"]
    out = {}
    parity = 0
    for lane, rows in sorted(te.items()):
        rs = unique(rows, {key(r) for r in tr[lane] + cal[lane]})
        assert rs
        n = rs[0]["n_actions"]
        t = bundle(rs, "B", 0.0, True)
        st0 = dict(test=len(rs), excluded=len(rows) - len(rs), seeds={})
        for seed in P["optimizer_seeds"]:
            result = {}
            for a in P["arms"] + ["Q"]:
                path = RUN / "models" / lane / str(seed) / (a + ".bin")
                net = load_net(path, n)
                m = measure(net, t)
                if a in ("K", "Q"):
                    best = prior_match = calls = 0
                    with torch.no_grad():
                        z, v = net(t[0])
                        prob = torch.softmax(z.masked_fill(~t[1], -1e9), 1)
                        for i, r in enumerate(rs):
                            u = nmap[lane, seed, r["family"]]
                            assert (
                                u["history"] == r["history"]
                                and u["legal"] == r["legal"]
                            )
                            pred = u["arms"]["B" if a == "K" else "Q"]
                            check(pred["search"])
                            c = Counter(r["legal"])
                            p = [float(prob[i, j]) / c[j] for j in r["legal"]]
                            assert np.allclose(
                                p, pred["prior"], rtol=1e-4, atol=2e-6
                            ), (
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
                                pred["search"]["best_debug"]
                                == r["reference"]["best_debug"]
                            )
                            calls += pred["search"]["evals"]
                    m.update(
                        prior_top1=prior_match, search_top1=best, search_evals=calls
                    )
                result[a] = m
            st0["seeds"][str(seed)] = result
        out[lane] = st0
    write(
        D / "VALIDATE142.json",
        dict(
            lanes=out,
            inference_parity=parity,
            scope="heldout B256 independent-rollout-stream proxy loss for all trained candidates; native inference and actual B/Q selected search, exact labels separate",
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
