from model144 import *
import time, shutil, statistics as st
from collections import defaultdict, Counter

P = read(D / "PLAN144.json")


def rootkey(r):
    return tuple(np.asarray(r["x"], dtype=np.float32)), tuple(r["history_debug"])


def auxkey(r, z):
    return tuple(np.asarray(z["x"], dtype=np.float32)), tuple(
        r["history_debug"] + z["suffix"]
    )


def unique(rs, features=None, histories=None):
    features = set() if features is None else set(features)
    histories = set() if histories is None else set(histories)
    out = []
    for r in rs:
        f, h = rootkey(r)
        if f not in features and h not in histories:
            out.append(r)
            features.add(f)
            histories.add(h)
    return out


def allkeys(rs):
    f = set()
    h = set()
    for r in rs:
        a, b = rootkey(r)
        f.add(a)
        h.add(b)
        for z in r["teachers143"]["OX"]["interior144"]["rows"]:
            a, b = auxkey(r, z)
            f.add(a)
            h.add(b)
    return f, h


def auxiliary(rs, exclude_f=None, exclude_h=None):
    fs, hs = allkeys([])
    fs.update(exclude_f or ())
    hs.update(exclude_h or ())
    for r in rs:
        f, h = rootkey(r)
        fs.add(f)
        hs.add(h)
    all0 = [
        (r, z, *auxkey(r, z))
        for r in rs
        for z in r["teachers143"]["OX"]["interior144"]["rows"]
    ]
    vals = defaultdict(set)
    for r, z, f, h in all0:
        vals[f].add(z["value_exact"])
    conflicts = {f for f, v in vals.items() if len(v) > 1}
    out = []
    c = Counter(raw=len(all0), conflict_features=len(conflicts))
    families = Counter()
    for r, z, f, h in all0:
        if f in conflicts:
            c["conflicting_rows"] += 1
            continue
        if f in fs or h in hs:
            c["duplicates_or_excluded"] += 1
            continue
        fs.add(f)
        hs.add(h)
        out.append((r, z))
        families[r["family"]] += 1
    c["retained"] = len(out)
    c["parents"] = len(families)
    assert (
        c["raw"] == c["retained"] + c["duplicates_or_excluded"] + c["conflicting_rows"]
    )
    return out, dict(c), families


def getrows(split):
    rs, m = load(split)
    assert len(m["results"]) == 23 and all(x["status"] == "PASS" for x in m["results"])
    by = defaultdict(list)
    for r in rs:
        rowcheck(r)
        by[r["lane"]].append(r)
    return by


def root_target(r, a, reference=False):
    b = r["reference"] if reference else r["B"]
    p = b["empirical"]
    v = b["empirical_value"]
    if a == "R" and not reference:
        q = r["teachers143"]["OX"]
        p = [0.5 * (x + y) for x, y in zip(p, q["inclusive143"])]
        v = 0.5 * (v + q["project143"])
    return p, v


def records(rs, a, aux=(), families=None, reference=False):
    rows = []
    for r in rs:
        p, v = root_target(r, a, reference)
        rows.append((r["x"], r["legal"], p, v, 1.0))
    if not reference and a in ("I", "X", "P"):
        for r, z in aux:
            w = P["aux_beta"] / families[r["family"]]
            rows.append(
                (
                    z["x"],
                    z["legal"],
                    z["policy_exact"] if a == "P" else z["empirical"],
                    z["value_empirical"] if a == "I" else z["value_exact"],
                    w,
                )
            )
    return rows


def tensor_records(rr, n):
    x = torch.tensor([r[0] for r in rr], dtype=torch.float32)
    mask = torch.zeros(len(rr), n, dtype=torch.bool)
    y = torch.zeros(len(rr), n)
    v = []
    w = []
    for i, (_, legal, p, value, weight) in enumerate(rr):
        for k, t in zip(legal, p):
            mask[i, k] = True
            y[i, k] += t
        v.append(value)
        w.append(weight)
    assert torch.allclose(y.sum(1), torch.ones(len(rr)), atol=1e-6)
    return (
        x,
        mask,
        y,
        torch.tensor(v, dtype=torch.float32),
        torch.tensor(w, dtype=torch.float32),
    )


def loss144(net, t):
    x, m, y, v, w = t
    z, u = net(x)
    lp = torch.log_softmax(z.masked_fill(~m, -1e9), 1)
    ce = -(w * (y * lp).sum(1)).sum() / w.sum()
    mse = (w * (u - v) ** 2).sum() / w.sum()
    return ce + mse, ce, mse


def measure(net, t):
    with torch.no_grad():
        a, b, c = loss144(net, t)
        return dict(loss=float(a), ce=float(b), mse=float(c))


def recsha(rs):
    return hashlib.sha256(
        json.dumps(rs, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def train():
    tr = getrows("train")
    cal = getrows("calibration")
    out = {}
    models = {}
    choices = {}
    for lane in sorted(tr):
        rows = tr[lane]
        rs = unique(rows)
        n = rs[0]["n_actions"]
        aux, c, fam = auxiliary(rs)
        tf, th = allkeys(rows)
        cr = unique(cal[lane], tf, th)
        assert cr
        ct = tensor_records(records(cr, "B", reference=True), n)
        stats = dict(
            rows=len(rs),
            duplicate_roots=len(rows) - len(rs),
            aux=c,
            calibration=len(cr),
            n_actions=n,
            targets={},
            seeds={},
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
                        "export_wall_ns",
                        "export_cpu_ns",
                    )
                }
                for k in ("B", "S", "M0", "OX")
            },
            trajectory_calls=sum(
                t["receipt"]["evals"] for r in rs for t in r["trajectory142"]
            ),
        )
        rr = {a: records(rs, a, aux, fam) for a in P["arms"]}
        for a, z in rr.items():
            stats["targets"][a] = dict(
                rows=len(z), weight=sum(x[-1] for x in z), sha256=recsha(z)
            )
        stats["aux_label_abs_diff"] = sum(
            abs(z["value_empirical"] - z["value_exact"]) for r, z in aux
        )
        stats["aux_label_changes"] = sum(
            abs(z["value_empirical"] - z["value_exact"]) > 1e-6 for r, z in aux
        )
        stats["aux_policy_changes"] = sum(
            max(abs(x - y) for x, y in zip(z["empirical"], z["policy_exact"])) > 1e-6
            for r, z in aux
        )
        for seed in P["optimizer_seeds"]:
            torch.manual_seed(seed)
            init = Net(n)
            ini = hashlib.sha256(bytes_net(init, n)).hexdigest()
            d = RUN / "models" / lane / str(seed)
            d.mkdir(parents=True, exist_ok=False)
            st0 = {}
            for a in P["arms"]:
                net = copy.deepcopy(init)
                assert hashlib.sha256(bytes_net(net, n)).hexdigest() == ini
                t = tensor_records(rr[a], n)
                op = torch.optim.Adam(net.parameters(), lr=P["lr"])
                curve = [measure(net, t)]
                wall = time.perf_counter_ns()
                cpu = time.process_time_ns()
                for i in range(P["epochs"]):
                    op.zero_grad(set_to_none=True)
                    z, _, _ = loss144(net, t)
                    assert torch.isfinite(z)
                    z.backward()
                    op.step()
                    if (i + 1) % 8 == 0:
                        curve.append(measure(net, t))
                wall = time.perf_counter_ns() - wall
                cpu = time.process_time_ns() - cpu
                path = d / (a + ".bin")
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
                for ref in ("B", "I")
            }
            for a in P["eligible"]
        }
        good = [
            a for a, v in diffs.items() if min(v["B"]) >= 0.01 and min(v["I"]) >= 0.0
        ]
        selected = max(good, key=lambda a: mean(diffs[a]["B"])) if good else "B"
        choices[lane] = dict(choice=selected, gains=diffs)
        for seed in P["optimizer_seeds"]:
            d = RUN / "models" / lane / str(seed)
            p = d / "Q.bin"
            shutil.copy2(d / (selected + ".bin"), p)
            models[str(p.relative_to(RUN))] = sha(p)
        out[lane] = stats
        print(
            "TRAIN",
            lane,
            len(rs),
            c,
            "label changes",
            stats["aux_label_changes"],
            "selected",
            selected,
            flush=True,
        )
    write(
        D / "TRAIN144.json",
        dict(
            lanes=out,
            model_hashes=models,
            torch=torch.__version__,
            device="cpu",
            scope="same interior states for I/X/P, identical cluster weights and optimizer updates, no new evaluator; export and actual optimizer costs separate. B/R root-only. Not equal optimization CPU.",
        ),
    )
    write(D / "SELECTION144.json", dict(lanes=choices, scope=P["selector"]))
    write(
        D / "FREEZE144.json",
        dict(
            binary_sha=sha(RUN / "mcts_demo144"),
            model_hashes=models,
            sources={
                n: sha(D / (n + ".json"))
                for n in ("TRAIN144", "SELECTION144", "STOP144", "FIT144")
            },
            scope="frozen before test generation",
        ),
    )
    print(
        "TRAINED",
        len(models),
        "paths",
        sum(z["rows"] for z in out.values()),
        "roots",
        sum(z["aux"]["retained"] for z in out.values()),
        "aux",
        flush=True,
    )


def auxiliary_metric(net, aux, n):
    if not aux:
        return None
    rr = [
        (z["x"], z["legal"], z["policy_exact"], z["value_exact"], 1.0) for _, z in aux
    ]
    x, m, y, v, w = tensor_records(rr, n)
    with torch.no_grad():
        zz, u = net(x)
        prob = torch.softmax(zz.masked_fill(~m, -1e9), 1)
        support = []
        for i, (r, z) in enumerate(aux):
            counts = Counter(z["legal"])
            support.append(
                sum(
                    float(prob[i, k]) / counts[k]
                    for k, t in zip(z["legal"], z["support"])
                    if t
                )
            )
        return dict(
            n=len(aux),
            mse=float(((u - v) ** 2).mean()),
            mae=float((u - v).abs().mean()),
            known_optimal_mass=mean(support),
        )


def validate():
    tr = getrows("train")
    cal = getrows("calibration")
    ac = getrows("acceptance")
    te = getrows("test")
    nr, _ = load("neural")
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    out = {}
    parity = 0
    for lane in sorted(te):
        fs, hs = allkeys(tr[lane] + cal[lane] + ac[lane])
        rs = unique(te[lane], fs, hs)
        assert rs
        n = rs[0]["n_actions"]
        aux, c, fam = auxiliary(rs, fs, hs)
        t = tensor_records(records(rs, "B", reference=True), n)
        st0 = dict(test=len(rs), excluded=len(te[lane]) - len(rs), aux=c, seeds={})
        for seed in P["optimizer_seeds"]:
            result = {}
            for a in P["arms"] + ["Q"]:
                path = RUN / "models" / lane / str(seed) / (a + ".bin")
                net = load_net(path, n)
                m = measure(net, t)
                m["interior_exact"] = auxiliary_metric(net, aux, n)
                if a in ("B", "Q"):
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
                            cc = Counter(r["legal"])
                            p = [float(prob[i, j]) / cc[j] for j in r["legal"]]
                            assert (
                                np.allclose(p, pred["prior"], rtol=1e-4, atol=2e-6)
                                and abs(float(v[i]) - pred["value"]) < 2e-5
                            )
                            parity += 1
                result[a] = m
            st0["seeds"][str(seed)] = result
        out[lane] = st0
    write(
        D / "VALIDATE144.json",
        dict(
            lanes=out,
            inference_parity=parity,
            scope="heldout root finite B256 and separately exact nonterminal interior labels; feature+typed-history exclusion from train/calibration/acceptance. Native B/Q inference parity.",
        ),
    )
    print(
        "VALIDATE",
        len(out),
        sum(z["test"] for z in out.values()),
        "interior",
        sum(z["aux"]["retained"] for z in out.values()),
        "parity",
        parity,
        flush=True,
    )


if __name__ == "__main__":
    train() if sys.argv[1] == "train" else validate()
