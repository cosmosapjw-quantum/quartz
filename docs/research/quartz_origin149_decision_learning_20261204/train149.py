from model149 import *
from gradient149 import step, rootloss, auxloss
from trust149 import step147
from value149 import step149
from decision149 import Guard, build_inner
import time, shutil, statistics as st
from collections import defaultdict, Counter

P = read(D / "PLAN149.json")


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
        for pair in r["teachers143"]["DV"]["expansion145"]["pairs"]:
            for z in pair.values():
                if not isinstance(z, dict):
                    continue
                a, b = auxkey(r, z)
                f.add(a)
                h.add(b)
    return f, h


def auxiliary(rs, exclude_f=None, exclude_h=None):
    fs = set(exclude_f or ())
    hs = set(exclude_h or ())
    for r in rs:
        f, h = rootkey(r)
        fs.add(f)
        hs.add(h)
    cand = [(r, p) for r in rs for p in r["teachers143"]["DV"]["expansion145"]["pairs"]]
    out = []
    c = Counter(raw=len(cand))
    fam = Counter()
    for r, p in cand:
        x, y = auxkey(r, p["exact"])
        u, v = auxkey(r, p["ordinary"])
        if x == u or y == v or x in fs or u in fs or y in hs or v in hs:
            c["duplicates_or_excluded"] += 1
            continue
        fs.update((x, u))
        hs.update((y, v))
        out.append((r, p))
        fam[r["family"]] += 1
    c["retained"] = len(out)
    c["parents"] = len(fam)
    c["same_depth"] = sum(p["same_depth"] for r, p in out)
    assert c["raw"] == c["retained"] + c["duplicates_or_excluded"]
    return out, dict(c), fam


def getrows(split):
    rs, m = load(split)
    assert len(m["results"]) == 23 and all(x["status"] == "PASS" for x in m["results"])
    by = defaultdict(list)
    for r in rs:
        rowcheck(r)
        # Validate complete raw receipts before retaining only consumed data.
        # The immutable raw files and hashes remain the evidence.
        for k in ("pairs143", "decision143", "extra"):
            r.pop(k, None)
        clock = (
            "evals",
            "wall_ns",
            "thread_cpu_ns",
            "child_cpu_ns",
            "audit_wall_ns",
            "audit_cpu_ns",
            "export_wall_ns",
            "export_cpu_ns",
        )
        for a, q in list(r["teachers143"].items()):
            keys = clock + ("bounds", "expansion145") if a == "DV" else clock
            r["teachers143"][a] = {k: q[k] for k in keys}
        r["trajectory142"] = [
            {"receipt": {"evals": t["receipt"]["evals"]}} for t in r["trajectory142"]
        ]
        if r["reference"] is not None:
            r["reference"] = {
                k: r["reference"][k] for k in ("empirical", "empirical_value")
            }
        r["B"] = {k: r["B"][k] for k in ("empirical", "empirical_value")}
        by[r["lane"]].append(r)
    return by


def root_target(r, a, reference=False):
    b = r["reference"] if reference else r["B"]
    return b["empirical"], b["empirical_value"]


def records(rs, a, aux=(), families=None, reference=False):
    rows = []
    for r in rs:
        p, v = root_target(r, a, reference)
        rows.append((r["x"], r["legal"], p, v, 1.0))
    if not reference and a in (
        "J",
        "E",
        "X",
        "P",
        "S",
        "S5",
        "U",
        "G",
        "T",
        "R",
        "L",
        "K",
        "H",
        "M",
        "EA",
        "XA",
    ):
        for r, pair in aux:
            z = pair["ordinary" if a == "J" else "exact"]
            w = P["aux_beta"] / families[r["family"]]
            pp = (
                z["policy_exact"]
                if a == "P"
                else [
                    0.75 * x + 0.25 * y
                    for x, y in zip(z["empirical"], z["policy_exact"])
                ]
                if a == "S"
                else [
                    0.5 * x + 0.5 * y for x, y in zip(z["empirical"], z["policy_exact"])
                ]
                if a == "S5"
                else z["empirical"]
            )
            rows.append(
                (
                    z["x"],
                    z["legal"],
                    pp,
                    z["value_empirical"] if a in ("J", "E", "EA") else z["value_exact"],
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


def loss149(net, t):
    x, m, y, v, w = t
    z, u = net(x)
    lp = torch.log_softmax(z.masked_fill(~m, -1e9), 1)
    ce = -(w * (y * lp).sum(1)).sum() / w.sum()
    mse = (w * (u - v) ** 2).sum() / w.sum()
    return ce + mse, ce, mse


def measure(net, t):
    with torch.no_grad():
        a, b, c = loss149(net, t)
        return dict(loss=float(a), ce=float(b), mse=float(c))


def recsha(rs):
    return hashlib.sha256(
        json.dumps(rs, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def partition(rows):
    inner0 = [r for r in rows if (r["family"] - P["train_seeds"][0]) % 4 == 0]
    inner = unique(inner0)
    fs, hs = allkeys(inner0)
    fit0 = [r for r in rows if (r["family"] - P["train_seeds"][0]) % 4 != 0]
    rs = unique(fit0, fs, hs)
    aux, c, fam = auxiliary(rs, fs, hs)
    assert inner and rs
    return rs, inner, aux, c, fam


def train():
    tr = getrows("train")
    cal = getrows("calibration")
    out = {}
    models = {}
    choices = {}
    decisions = {}
    hist = read(D / "HISTORY149.json")["model"]
    for lane in sorted(tr):
        rows = tr[lane]
        rs, inner, aux, c, fam = partition(rows)
        n = rs[0]["n_actions"]
        it = tensor_records(records(inner, "B"), n)
        decisions[lane] = build_inner(inner, lane)
        guard = Guard(it, decisions[lane])
        tf, th = allkeys(rows)
        cr = unique(cal[lane], tf, th)
        assert cr
        ct = tensor_records(records(cr, "B", reference=True), n)
        stats = dict(
            rows=len(rs),
            inner=len(inner),
            decision_rows=len(guard.rows),
            decision_exact=sum(
                r["source"] != "verified_native_interval" for r in decisions[lane]
            ),
            decision_wall_ns=sum(r["reference_wall_ns"] for r in decisions[lane]),
            fit_families=[r["family"] for r in rs],
            inner_families=[r["family"] for r in inner],
            inner_sha=recsha(records(inner, "B")),
            excluded_roots=len(rows) - len(rs) - len(inner),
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
                for k in ("B", "OS", "OX", "M0", "LX", "TL", "CA", "DV")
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
            abs(z["value_empirical"] - z["value_exact"])
            for r, p in aux
            for z in [p["exact"]]
        )
        stats["aux_label_changes"] = sum(
            abs(z["value_empirical"] - z["value_exact"]) > 1e-6
            for r, p in aux
            for z in [p["exact"]]
        )
        stats["aux_policy_changes"] = sum(
            max(abs(x - y) for x, y in zip(z["empirical"], z["policy_exact"])) > 1e-6
            for r, p in aux
            for z in [p["exact"]]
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
                rt = tensor_records(rr[a][: len(rs)], n)
                at = (
                    tensor_records(rr[a][len(rs) :], n)
                    if len(rr[a]) > len(rs)
                    else None
                )
                curve = [measure(net, rt)]
                logs = []
                trials = []
                value_logs = []
                state = {"curvature": 1.0}
                op = (
                    torch.optim.Adam(net.parameters(), lr=P["adam_lr"])
                    if a in ("BA", "EA", "XA")
                    else None
                )
                wall = time.perf_counter_ns()
                cpu = time.process_time_ns()
                for i in range(P["epochs"]):
                    if a in ("L", "K", "H", "M"):
                        z = step149(
                            net,
                            rt,
                            at,
                            it,
                            P["lr"],
                            a,
                            state,
                            hist if a == "H" else None,
                            guard if a == "M" else None,
                        )
                        value_logs.append(z)
                    elif a in ("D", "T", "R"):
                        z = step147(
                            net,
                            rt,
                            at if a != "D" else None,
                            P["lr"],
                            0.25 if a == "R" else 0.0,
                        )
                        trials.append(z)
                    elif a in ("U", "G") and at is not None:
                        z = step(net, rt, at, P["lr"], a != "U")
                        logs.append(z)
                    else:
                        net.zero_grad(set_to_none=True)
                        z, _, _ = loss149(net, t)
                        z = z * t[-1].sum() / len(rs)
                        assert torch.isfinite(z)
                        z.backward()
                        if op is not None:
                            op.step()
                        else:
                            with torch.no_grad():
                                for p in net.parameters():
                                    p.add_(p.grad, alpha=-P["lr"])
                    if (i + 1) % 8 == 0:
                        curve.append(measure(net, rt))
                if logs:
                    with (RUN / "GRADIENT149.jsonl").open("a") as f:
                        for i, z in enumerate(logs):
                            f.write(
                                json.dumps(
                                    dict(lane=lane, seed=seed, arm=a, step=i, **z),
                                    sort_keys=True,
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                if trials:
                    with (RUN / "TRUST149.jsonl").open("a") as f:
                        for i, z in enumerate(trials):
                            f.write(
                                json.dumps(
                                    dict(lane=lane, seed=seed, arm=a, step=i, **z),
                                    sort_keys=True,
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                if value_logs:
                    with (RUN / "VALUE149.jsonl").open("a") as f:
                        for i, z in enumerate(value_logs):
                            f.write(
                                json.dumps(
                                    dict(lane=lane, seed=seed, arm=a, step=i, **z),
                                    sort_keys=True,
                                    allow_nan=False,
                                )
                                + "\n"
                            )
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
                    inner=measure(net, it),
                    value_steps=len(value_logs),
                    value_accepted=sum(z["aux_scale"] > 0 for z in value_logs),
                    value_trials=sum(len(z["trials"]) for z in value_logs),
                    train_wall_ns=wall,
                    train_cpu_ns=cpu,
                    params=sum(w.numel() for w in net.parameters()),
                    gradient_steps=len(logs),
                    conflicts=sum(x["conflict"] for x in logs),
                    guard_reject=sum(x["rejected"] for x in logs),
                    root_increase=sum(
                        x["actual_loss"] > x["before"] + 1e-7 for x in logs
                    ),
                    trust_steps=len(trials),
                    aux_accepted=sum(x["aux_scale"] > 0 for x in trials),
                    aux_partial=sum(0 < x["aux_scale"] < 1 for x in trials),
                    root_backtracks=sum(x["root_scale"] < 1 for x in trials),
                    root_trials=sum(len(x["root_trials"]) for x in trials),
                    aux_trials=sum(len(x["aux_trials"]) for x in trials),
                )
            stats["seeds"][str(seed)] = st0
        diffs = {
            a: {
                ref: [
                    (z[ref]["calibration"]["loss"] - z[a]["calibration"]["loss"])
                    / z[ref]["calibration"]["loss"]
                    for z in stats["seeds"].values()
                ]
                for ref in ("B", "J", "E")
            }
            for a in P["eligible"]
        }
        good = [
            a
            for a, v in diffs.items()
            if min(v["B"]) >= 0.01 and min(v["J"]) >= 0.0 and min(v["E"]) >= 0.0
        ]
        selected = max(good, key=lambda a: mean(diffs[a]["B"])) if good else "B"
        soft = min(
            ("X", "S", "S5", "P"),
            key=lambda a: mean(z[a]["inner"]["loss"] for z in stats["seeds"].values()),
        )
        choices[lane] = dict(choice=selected, gains=diffs, inner_soft=soft)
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
    write(D / "INNER_DECISION149.json", dict(lanes=decisions, scope=P["decision"]))
    write(
        D / "TRAIN149.json",
        dict(
            value_sha=sha(RUN / "VALUE149.jsonl"),
            gradient_sha=sha(RUN / "GRADIENT149.jsonl"),
            trust_sha=sha(RUN / "TRUST149.jsonl"),
            lanes=out,
            model_hashes=models,
            torch=torch.__version__,
            device="cpu",
            scope="J ordinary matched first-expansion, E/X/P identical exact-selected states, raw evaluation vs exact value/policy. SGD48 .08, U value-only G prior guard, D stable root, T/R finite trust with rho0/.25, S soft policy. L/K/H/M inner validation-controlled update, H historical conditional feasibility, M exact paired interval regret guard, S5 soft .5, BA/EA/XA actual Adam .01, separate same-state raw/exact contrast. Same sample counts do not imply same optimizer CPU.",
        ),
    )
    write(D / "SELECTION149.json", dict(lanes=choices, scope=P["selector"]))
    write(
        D / "FREEZE149.json",
        dict(
            binary_sha=sha(RUN / "mcts_demo149"),
            model_hashes=models,
            sources={
                n: sha(D / (n + ".json"))
                for n in (
                    "TRAIN149",
                    "SELECTION149",
                    "STOP149",
                    "ALLOC149",
                    "HISTORY149",
                    "INNER_DECISION149",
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
        "roots",
        sum(z["aux"]["retained"] for z in out.values()),
        "aux",
        flush=True,
    )


def auxiliary_metric(net, aux, n):
    if not aux:
        return None
    zz = [p["exact"] for _, p in aux]
    rr = [(z["x"], z["legal"], z["policy_exact"], z["value_exact"], 1.0) for z in zz]
    x, m, y, v, w = tensor_records(rr, n)
    with torch.no_grad():
        logits, u = net(x)
        prob = torch.softmax(logits.masked_fill(~m, -1e9), 1)
        support = []
        for i, z in enumerate(zz):
            counts = Counter(z["legal"])
            support.append(
                sum(
                    float(prob[i, k]) / counts[k]
                    for k, t in zip(z["legal"], z["support"])
                    if t
                )
            )
        err = (u - v) ** 2

        def sub(ids):
            return (
                dict(
                    n=len(ids),
                    mse=float(err[ids].mean()),
                    known_optimal_mass=mean(support[i] for i in ids),
                )
                if ids
                else None
            )

        return dict(
            n=len(zz),
            mse=float(err.mean()),
            mae=float((u - v).abs().mean()),
            known_optimal_mass=mean(support),
            classes={
                str(k): sub([i for i, z in enumerate(zz) if z["value_exact"] == k])
                for k in (-1, 0, 1)
            },
            disagreement=sub(
                [
                    i
                    for i, z in enumerate(zz)
                    if abs(z["value_empirical"] - z["value_exact"]) > 1e-6
                ]
            ),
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
        D / "VALIDATE149.json",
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
