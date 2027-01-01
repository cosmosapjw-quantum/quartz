from search_audit149 import *
import numpy as np, struct


def numpy_forward(path, n, rs):
    raw = path.read_bytes()
    assert raw[:8] == b"QZ139MLP" and struct.unpack("<III", raw[8:20]) == (256, 32, n)
    z = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    i = 0

    def take(shape):
        nonlocal i
        k = math.prod(shape)
        a = z[i : i + k].reshape(shape)
        i += k
        return a

    w = take((32, 256))
    b = take((32,))
    wp = take((n, 32))
    bp = take((n,))
    wv = take((1, 32))
    bv = take((1,))
    assert i == len(z)
    x = np.array([r["x"] for r in rs])
    h = np.maximum(0, x @ w.T + b)
    logits = h @ wp.T + bp
    vs = np.tanh(h @ wv.T + bv).reshape(-1)
    prob = []
    ce = mse = 0.0
    for i, r in enumerate(rs):
        legal = np.array(r["legal"])
        ids = np.unique(legal)
        z = logits[i, ids]
        z = z - np.max(z)
        lp = z - np.log(np.exp(z).sum())
        idx = {a: k for k, a in enumerate(ids)}
        c = C.Counter(r["legal"])
        prob.append([float(np.exp(lp[idx[a]])) / c[a] for a in legal])
        ce -= sum(p * lp[idx[a]] for a, p in zip(legal, r["reference"]["empirical"]))
        mse += (vs[i] - r["reference"]["empirical_value"]) ** 2
    n0 = len(rs)
    return (
        dict(loss=float((ce + mse) / n0), ce=float(ce / n0), mse=float(mse / n0)),
        prob,
        vs,
    )


def keys(r, z=None):
    x = r if z is None else z
    return tuple(np.asarray(x["x"], dtype=np.float32)), tuple(
        r["history_debug"] + (z["suffix"] if z else [])
    )


def allkeys(rs):
    f = set()
    h = set()
    for r in rs:
        for z in [None] + [
            p[tag]
            for p in r["teachers143"]["DV"]["expansion145"]["pairs"]
            for tag in ("exact", "ordinary")
        ]:
            x, y = keys(r, z)
            f.add(x)
            h.add(y)
    return f, h


def uniq(rs, seen=None):
    f, h = (set(), set()) if seen is None else (set(seen[0]), set(seen[1]))
    out = []
    for r in rs:
        x, y = keys(r)
        if x in f or y in h:
            continue
        out.append(r)
        f.add(x)
        h.add(y)
    return out


def getaux(rs, seen=None):
    f, h = (set(), set()) if seen is None else (set(seen[0]), set(seen[1]))
    for r in rs:
        a, b = keys(r)
        f.add(a)
        h.add(b)
    cand = [(r, p) for r in rs for p in r["teachers143"]["DV"]["expansion145"]["pairs"]]
    ct = C.Counter(raw=len(cand))
    out = []
    fam = C.Counter()
    for r, p in cand:
        x, y = keys(r, p["exact"])
        u, v = keys(r, p["ordinary"])
        if x == u or y == v or x in f or u in f or y in h or v in h:
            ct["duplicates_or_excluded"] += 1
            continue
        out.append((r, p))
        f.update((x, u))
        h.update((y, v))
        fam[r["family"]] += 1
    ct["retained"] = len(out)
    ct["parents"] = len(fam)
    ct["same_depth"] = sum(p["same_depth"] for r, p in out)
    return out, dict(ct), fam


def independent_records(rs, aux, fam, a):
    rows = [
        (r["x"], r["legal"], r["B"]["empirical"], r["B"]["empirical_value"], 1.0)
        for r in rs
    ]
    if a in (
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
            p = (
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
            v = z["value_empirical"] if a in ("J", "E", "EA") else z["value_exact"]
            w = P["aux_beta"] / fam[r["family"]]
            rows.append((z["x"], z["legal"], p, v, w))
    return rows


def aux_metric(path, n, aux):
    if not aux:
        return None
    zz = [p["exact"] for _, p in aux]
    rs = [
        dict(
            x=z["x"],
            legal=z["legal"],
            reference=dict(
                empirical=z["policy_exact"], empirical_value=z["value_exact"]
            ),
        )
        for z in zz
    ]
    _, prob, v = numpy_forward(path, n, rs)
    target = np.array([z["value_exact"] for z in zz])
    m = [sum(p for p, t in zip(q, z["support"]) if t) for q, z in zip(prob, zz)]
    err = (v - target) ** 2

    def sub(ids):
        return (
            dict(
                n=len(ids),
                mse=float(np.mean(err[ids])),
                known_optimal_mass=st.mean(m[i] for i in ids),
            )
            if ids
            else None
        )

    return dict(
        n=len(aux),
        mse=float(np.mean(err)),
        mae=float(np.mean(np.abs(v - target))),
        known_optimal_mass=st.mean(m),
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


def close_metrics(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and set(a) == set(b)
            and all(close_metrics(v, b[k]) for k, v in a.items())
        )
    if a is None:
        return b is None
    return abs(a - b) < 2e-5


def part(rows):
    inner0 = [r for r in rows if (r["family"] - P["train_seeds"][0]) % 4 == 0]
    inner = uniq(inner0)
    seen = allkeys(inner0)
    fit0 = [r for r in rows if (r["family"] - P["train_seeds"][0]) % 4 != 0]
    tr = uniq(fit0, seen)
    au, ct, fam = getaux(tr, seen)
    return tr, inner, au, ct, fam


def quality(data, nr, games):
    t = read(D / "TRAIN149.json")
    v = read(D / "VALIDATE149.json")
    sel = read(D / "SELECTION149.json")
    f = read(D / "FREEZE149.json")
    assert f["binary_sha"] == sha(RUN / "mcts_demo149") and all(
        sha(D / (k + ".json")) == h for k, h in f["sources"].items()
    )
    assert len(f["model_hashes"]) == 920 and f["model_hashes"] == t["model_hashes"]
    for p, h in f["model_hashes"].items():
        assert sha(RUN / p) == h
    alias = {}
    gain = {}
    auxgain = {}
    active = {}
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    selected = []
    exact_rows = {}
    contrasts = [
        ("J", "B"),
        ("E", "J"),
        ("X", "E"),
        ("P", "X"),
        ("S", "P"),
        ("S", "X"),
        ("U", "X"),
        ("G", "U"),
        ("D", "B"),
        ("T", "D"),
        ("R", "T"),
        ("XA", "BA"),
        ("EA", "BA"),
        ("XA", "EA"),
        ("S5", "S"),
        ("L", "R"),
        ("K", "L"),
        ("K", "D"),
        ("H", "K"),
        ("M", "K"),
        ("X", "B"),
        ("P", "B"),
        ("Q", "B"),
    ]
    for l, z in t["lanes"].items():
        all0 = data["train"][l]
        tr, inner, au, ct, fam = part(all0)
        cal = uniq(data["calibration"][l], allkeys(all0))
        seen = allkeys(all0 + data["calibration"][l] + data["acceptance"][l])
        te = uniq(data["test"][l], seen)
        at, ctt, _ = getaux(te, seen)
        assert (
            len(inner) == z["inner"]
            and [r["family"] for r in inner] == z["inner_families"]
            and [r["family"] for r in tr] == z["fit_families"]
        )
        assert (
            hashlib.sha256(
                json.dumps(
                    independent_records(inner, [], {}, "B"),
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            ).hexdigest()
            == z["inner_sha"]
        )
        assert (
            len(tr) == z["rows"]
            and len(cal) == z["calibration"]
            and len(te) == v["lanes"][l]["test"]
            and ct == z["aux"]
            and ctt == v["lanes"][l]["aux"]
        )
        assert (
            z["teacher"]["B"]["evals"]
            == z["teacher"]["OS"]["evals"]
            == z["teacher"]["LX"]["evals"]
            == z["teacher"]["TL"]["evals"]
            == z["teacher"]["CA"]["evals"]
            == z["teacher"]["DV"]["evals"]
            == z["teacher"]["OX"]["evals"]
            == z["teacher"]["M0"]["evals"]
        )
        for r in te:
            exact_rows[l, r["family"]] = r
        n = z["n_actions"]
        rr = {}
        for a in P["arms"]:
            rows = independent_records(tr, au, fam, a)
            rr[a] = rows
            assert all(
                abs(sum(p) - 1) < 1e-5 and min(p) >= 0 for x, legal, p, v0, w in rows
            )
            h = hashlib.sha256(
                json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            assert z["targets"][a] == dict(
                rows=len(rows), weight=sum(x[-1] for x in rows), sha256=h
            )
            counts["teacher_target_checks"] += len(rows)
        for i in range(len(tr), len(rr["E"])):
            x, le, p, y, w = rr["E"][i]
            xx, ll, pp, yy, ww = rr["X"][i]
            assert (x, le, p, w) == (xx, ll, pp, ww)
            assert (x, le, yy, w) == (
                rr["P"][i][0],
                rr["P"][i][1],
                rr["P"][i][3],
                rr["P"][i][4],
            )
        assert (
            abs(sum(x[-1] for x in rr["E"][len(tr) :]) - P["aux_beta"] * ct["parents"])
            < 1e-10
        )
        assert (
            len(
                {
                    len(rr[a])
                    for a in (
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
                    )
                }
            )
            == 1
        )
        assert (
            rr["U"]
            == rr["G"]
            == rr["X"]
            == rr["T"]
            == rr["R"]
            == rr["L"]
            == rr["K"]
            == rr["H"]
            == rr["M"]
            == rr["XA"]
            and rr["E"] == rr["EA"]
        )
        assert rr["D"] == rr["BA"] == rr["B"]
        assert [x[-1] for x in rr["J"]] == [x[-1] for x in rr["E"]]
        diffs = {a: {b: [] for b in ("B", "J", "E")} for a in P["eligible"]}
        gg = {a + "vs" + b: [] for a, b in contrasts}
        ag = {a + "vs" + b: [] for a, b in contrasts}
        aliases = {}
        chosen = sel["lanes"][l]["choice"]
        if chosen != "B":
            selected.append(l)
        for seed in P["optimizer_seeds"]:
            ss = z["seeds"][str(seed)]
            vv = v["lanes"][l]["seeds"][str(seed)]
            d = RUN / "models" / l / str(seed)
            assert (
                len({x["init_sha"] for x in ss.values()}) == 1
                and all(x["steps"] == 48 for x in ss.values())
                and sha(d / "Q.bin") == sha(d / (chosen + ".bin"))
            )
            for a in P["arms"] + ["Q"]:
                p = d / (a + ".bin")
                m, pr, vals = numpy_forward(p, n, te)
                if a != "Q":
                    assert sha(p) == ss[a]["model_sha"]
                assert all(abs(m[k] - vv[a][k]) < 2e-5 for k in m), (
                    l,
                    seed,
                    a,
                    m,
                    vv[a],
                )
                counts["independent_model_loss_checks"] += 1
                am = aux_metric(p, n, at)
                assert (am is None) == (vv[a]["interior_exact"] is None)
                if am:
                    assert close_metrics(am, vv[a]["interior_exact"])
                    counts["independent_aux_model_checks"] += 1
                if a != "Q":
                    iz = [
                        dict(
                            x=r["x"],
                            legal=r["legal"],
                            reference=dict(
                                empirical=r["B"]["empirical"],
                                empirical_value=r["B"]["empirical_value"],
                            ),
                        )
                        for r in inner
                    ]
                    mi, _, _ = numpy_forward(p, n, iz)
                    assert all(abs(mi[k] - ss[a]["inner"][k]) < 2e-5 for k in mi)
                    m0, _, _ = numpy_forward(p, n, cal)
                    assert all(abs(m0[k] - ss[a]["calibration"][k]) < 2e-5 for k in m0)
                    counts["independent_calibration_loss_checks"] += 1
                if a in ("B", "Q"):
                    for r, p0, val in zip(te, pr, vals):
                        nn = nmap[l, seed, r["family"]]["arms"][a]
                        assert (
                            np.allclose(p0, nn["prior"], atol=2e-6, rtol=1e-4)
                            and abs(val - nn["value"]) < 2e-5
                        )
                        counts["numpy_native_inference_checks"] += 1
            for a in P["eligible"]:
                for ref in ("B", "J", "E"):
                    diffs[a][ref].append(
                        (ss[ref]["calibration"]["loss"] - ss[a]["calibration"]["loss"])
                        / ss[ref]["calibration"]["loss"]
                    )
            for a, b in contrasts:
                gg[a + "vs" + b].append((vv[b]["loss"] - vv[a]["loss"]) / vv[b]["loss"])
                if at:
                    x = vv[a]["interior_exact"]
                    y = vv[b]["interior_exact"]
                    ag[a + "vs" + b].append(
                        dict(
                            mse_gain=y["mse"] - x["mse"],
                            known_mass_gain=x["known_optimal_mass"]
                            - y["known_optimal_mass"],
                        )
                    )
        soft = min(
            ("X", "S", "S5", "P"),
            key=lambda a: st.mean(
                z["seeds"][str(seed)][a]["inner"]["loss"]
                for seed in P["optimizer_seeds"]
            ),
        )
        assert soft == sel["lanes"][l]["inner_soft"]
        good = [
            a
            for a, ds in diffs.items()
            if min(ds["B"]) >= 0.01 and min(ds["J"]) >= 0.0 and min(ds["E"]) >= 0.0
        ]
        assert (
            max(good, key=lambda a: st.mean(diffs[a]["B"])) if good else "B"
        ) == chosen and diffs == sel["lanes"][l]["gains"]
        for k in gg:
            a, b = k.split("vs")
            aliases[k] = all(
                sha(RUN / "models" / l / str(s) / (a + ".bin"))
                == sha(RUN / "models" / l / str(s) / (b + ".bin"))
                for s in P["optimizer_seeds"]
            )
        gain[l] = {a: st.mean(ds) for a, ds in gg.items()}
        auxgain[l] = {
            a: {k: st.mean(z[k] for z in ds) for k in ("mse_gain", "known_mass_gain")}
            for a, ds in ag.items()
            if ds
        }
        alias[l] = aliases
    for a, b in contrasts:
        k = a + "vs" + b
        active[k] = [l for l in gain if not alias[l][k]]
    oracle = {
        (z["lane"], z["family"]): {int(k): a for k, a in z["values"].items()}
        for z in read(D / "EXTERNAL149.json")["oracles"]
    }
    exact = C.defaultdict(lambda: C.defaultdict(C.Counter))
    nn_exact = C.defaultdict(lambda: C.defaultdict(C.Counter))
    rows = {(r["lane"], r["family"]): r for rs in data["test"].values() for r in rs}
    for k, vs in oracle.items():
        r = rows[k]
        assert set(vs) == set(r["legal"])
        best = max(vs.values())
        for a, q in [
            *r["teachers143"].items(),
            ("Ref", r["reference"]),
            *r["extra"].items(),
        ]:
            assert all(
                lo <= vs[m] <= hi for m, (lo, hi) in zip(q["legal"], q["bounds"])
            )
            if q["certificate"]:
                assert vs[q["best"]] == best
            if q["teacher_witness143"] is not None:
                assert vs[q["teacher_witness143"]] == best
            zz = exact[k[0]][a]
            zz["n"] += 1
            zz["optimal"] += vs[q["best"]] == best
            zz["regret"] += best - vs[q["best"]]
            counts["oracle_search_receipts"] += 1
        if k not in exact_rows:
            continue
        for seed in P["optimizer_seeds"]:
            for a, nn in nmap[k[0], seed, k[1]]["arms"].items():
                q = nn["search"]
                assert all(
                    lo <= vs[m] <= hi for m, (lo, hi) in zip(q["legal"], q["bounds"])
                )
                zz = nn_exact[k[0]][a]
                zz["n"] += 1
                zz["optimal"] += vs[q["best"]] == best
                zz["regret"] += best - vs[q["best"]]
                zz["prior_regret"] += best - sum(
                    x * vs[m] for x, m in zip(nn["prior"], q["legal"])
                )

    def game_summary(rs, sp):
        all0 = C.Counter()
        active0 = C.Counter()
        per = C.defaultdict(C.Counter)
        pairs = C.defaultdict(list)
        costs = C.defaultdict(lambda: C.defaultdict(C.Counter))
        gate = read(D / "STOP149.json")["native"]
        for r in rs:
            l = r["lane"]
            on = l in selected if sp == "arena" else gate[l]["choice"] is not None
            w = r["candidate_wdl"]
            cat = (
                "censored"
                if w is None
                else "win"
                if w == 1
                else "loss"
                if w == -1
                else "draw"
            )
            for c in (all0, per[l], active0 if on else C.Counter()):
                c["games"] += 1
                c[cat] += 1
                c["plies"] += len(r["moves"])
            pairs[l, r["_opt"], r["family"]].append(w)
            for z in r["moves"]:
                q = z["receipt"]
                costs[l][z["network"]].update(
                    moves=1,
                    evals=q["evals"],
                    cpu=cost(q)["cpu"],
                    wall=cost(q)["wall"],
                    stops=int(q["stop"] == "risk_halt"),
                )
        scores = C.defaultdict(list)
        for (l, o, s), vs in pairs.items():
            assert len(vs) == 2
            if None not in vs:
                scores[l].append(sum((w + 1) / 2 for w in vs) / 2)
        return dict(
            total=dict(all0),
            active=dict(active0),
            per_lane={k: dict(v) for k, v in per.items()},
            cost={l: {k: dict(v) for k, v in a.items()} for l, a in costs.items()},
            complete_pair_scores=dict(scores),
        )

    return dict(
        active=active,
        aliases=alias,
        gains=gain,
        aux_gains=auxgain,
        selected=selected,
        search_exact={k: {a: dict(z) for a, z in v.items()} for k, v in exact.items()},
        neural_exact={
            k: {a: dict(z) for a, z in v.items()} for k, v in nn_exact.items()
        },
        arenas={sp: game_summary(rs, sp) for sp, rs in games.items()},
        inference_parity=counts["numpy_native_inference_checks"],
    )
