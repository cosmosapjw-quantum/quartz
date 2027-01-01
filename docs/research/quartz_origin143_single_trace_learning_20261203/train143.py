from model143 import *
import time, shutil
from collections import defaultdict

P = read(D / "PLAN143.json")


def mixed(r, arm, eps):
    ts = r["teachers143"]
    b = ts["B"]
    p = b["empirical"]
    vb = b["empirical_value"]
    if arm == "B":
        return p, vb, 0.0
    if arm == "T":
        return ts["T"]["empirical"], ts["T"]["empirical_value"], 0.0
    q = ts["S" if arm == "S25" else "O"]
    target = q["inclusive143" if arm == "OC" else "strict143"]
    a = {"S25": 0.25, "O25": 0.25, "OC": 0.5, "OV": 1.0, "O100": 1.0}[arm]
    z = (
        p
        if arm == "OV" or np.allclose(p, target, rtol=0, atol=1e-7)
        else [(1 - a) * x + a * y for x, y in zip(p, target)]
    )
    v = vb if abs(vb - q["project143"]) <= 1e-7 else vb + a * (q["project143"] - vb)
    d = [y - x for x, y in zip(p, z)]
    g = sum(x * (l if x >= 0 else u) for x, (l, u) in zip(d, q["bounds"]))
    assert g >= -2e-6
    return z, v, g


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
        w.append(1)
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
        rs = unique(rows)
        assert rs
        cr = unique(cal[lane], {key(r) for r in rows})
        assert cr and len(cal[lane]) == 24
        ep = 0.0
        ct = bundle(cr, "B", ep, True)
        stats = dict(
            rows=len(rs),
            duplicate_rows=len(rows) - len(rs),
            onpolicy_roots=sum(bool(r["trajectory142"]) for r in rs),
            trajectory_calls=sum(
                x["receipt"]["evals"] for r in rs for x in r["trajectory142"]
            ),
            calibration=len(cr),
            calibration_excluded=24 - len(cr),
            n_actions=n,
            eps=ep,
            teacher={
                k: {
                    j: sum(r["teachers143"][k][j] for r in rs)
                    for j in (
                        "evals",
                        "wall_ns",
                        "thread_cpu_ns",
                        "child_cpu_ns",
                        "audit_wall_ns",
                        "audit_cpu_ns",
                    )
                }
                for k in ("B", "S", "O", "T")
            },
            targets={},
            seeds={},
        )
        for a in P["arms"]:
            zz = [mixed(r, a, ep) for r in rs]
            stats["targets"][a] = dict(
                policy=sum(
                    not np.allclose(r["B"]["empirical"], z, rtol=0, atol=1e-6)
                    for r, (z, v, lb) in zip(rs, zz)
                ),
                value=sum(
                    abs(r["B"]["empirical_value"] - v) > 1e-6
                    for r, (z, v, lb) in zip(rs, zz)
                ),
                l1=sum(
                    sum(abs(x - y) for x, y in zip(r["B"]["empirical"], z))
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
            a: {
                ref: [
                    (z[ref]["calibration"]["loss"] - z[a]["calibration"]["loss"])
                    / z[ref]["calibration"]["loss"]
                    for z in stats["seeds"].values()
                ]
                for ref in ("B", "T")
            }
            for a in P["eligible"]
        }
        good = [
            a for a, v in diffs.items() if min(v["B"]) >= 0.01 and min(v["T"]) >= 0.0
        ]
        selected = max(good, key=lambda a: mean(diffs[a]["B"])) if good else "B"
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
        D / "TRAIN143.json",
        dict(
            lanes=out,
            model_hashes=models,
            torch=torch.__version__,
            device="cpu",
            scope="single-trace equal evaluator-call S/O vs B; T wall-target comparator; same shared trajectories and optimizer steps",
        ),
    )
    write(
        D / "SELECTION143.json",
        dict(
            lanes=choices,
            scope="calibration only; each seed >=1% loss gain vs B, nonnegative vs T",
        ),
    )
    write(
        D / "FREEZE143.json",
        dict(
            binary_sha=sha(RUN / "mcts_demo143"),
            model_hashes=models,
            sources={
                n: sha(D / (n + ".json"))
                for n in ("TRAIN143", "SELECTION143", "STOP143", "FIT143")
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
    ac = getrows("acceptance")
    nr, _ = load("neural")
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    eps = {}
    sel = read(D / "SELECTION143.json")["lanes"]
    out = {}
    parity = 0
    for lane, rows in sorted(te.items()):
        rs = unique(rows, {key(r) for r in tr[lane] + cal[lane] + ac[lane]})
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
                if a in ("B", "Q"):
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
                            pred = u["arms"][a]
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
        D / "VALIDATE143.json",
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
