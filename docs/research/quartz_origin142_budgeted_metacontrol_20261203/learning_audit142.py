from search_audit142 import *
from model142 import key
import numpy as np, struct


def unique(rs, seen=None):
    seen = set() if seen is None else set(seen)
    a = []
    for r in rs:
        k = key(r)
        if k not in seen:
            a.append(r)
            seen.add(k)
    return a


def independent_target(r, a):
    p = np.array(r["p"], dtype=np.float64)
    q = np.array(r["q"], dtype=np.float64)
    vb = r["value_b"]
    vq = r["value_q"]
    if a == "K":
        return (
            np.array(r["K"]["empirical"], dtype=np.float64),
            r["K"]["empirical_value"],
            0.0,
        )
    if a in ("B", "W0"):
        return p, vb, 0.0
    if a in ("A25", "A50", "A100", "W50"):
        z = {"A25": 0.25, "A50": 0.5, "A100": 1.0, "W50": 0.5}[a]
        return (
            (p if np.max(np.abs(p - q)) <= 1e-7 else (1 - z) * p + z * q),
            vb if abs(vb - vq) <= 1e-7 else (1 - z) * vb + z * vq,
            0.0,
        )
    d = q - p
    tv = 0.5 * np.abs(d).sum()
    l, u = np.array(r["J"]["bounds"]).T
    g = float(np.dot(d, np.where(d >= 0, l, u)))
    a0 = min(0.5, 0.125 / tv) if tv > 1e-7 and g > 1e-8 else 0.0
    v0 = a0 if a0 else 0.25
    z = p + a0 * d if a0 and a != "DV" else p
    assert 0.5 * np.abs(z - p).sum() <= 0.125 + 1e-7
    val = vb + v0 * (vq - vb) if a != "DP" and abs(vb - vq) > 1e-7 else vb
    return z, val, g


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


def quality(data, nr, games):
    t = read(D / "TRAIN142.json")
    v = read(D / "VALIDATE142.json")
    sel = read(D / "SELECTION142.json")
    f = read(D / "FREEZE142.json")
    assert f["binary_sha"] == sha(RUN / "mcts_demo142") and all(
        sha(D / (k + ".json")) == h for k, h in f["sources"].items()
    )
    assert len(f["model_hashes"]) == 368 and f["model_hashes"] == t["model_hashes"]
    for p, h in f["model_hashes"].items():
        assert sha(RUN / p) == h
    alias = {}
    gain = {}
    active = {}
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    selected = []
    exact_rows = {}
    contrasts = P["arms"] + ["Q", "W0vsB", "DvsB", "DPvsD", "DVvsD", "A25vsB"]
    for l, z in t["lanes"].items():
        all0 = data["train"][l]
        tr = unique([r for r in all0 if r["matched142"]])
        cal = unique(data["calibration"][l], {key(r) for r in all0})
        te = unique(data["test"][l], {key(r) for r in all0 + data["calibration"][l]})
        assert (
            len(tr) == z["rows"]
            and len(cal) == z["calibration"]
            and len(te) == v["lanes"][l]["test"]
        )
        assert (
            z["teacher"]["B"]["evals"] + z["teacher"]["J"]["evals"]
            == z["teacher"]["K"]["evals"]
            == sum(r["teacher_debit142"] for r in tr)
        )
        assert z["unmatched"] == sum(not r["matched142"] for r in all0)
        for r in te:
            exact_rows[l, r["family"]] = r
        n = z["n_actions"]
        for a in P["arms"]:
            qq = [independent_target(r, a) for r in tr]
            assert all(np.min(p) >= 0 and abs(p.sum() - 1) < 1e-6 for p, v0, lb in qq)
            policy = sum(
                np.max(np.abs(p - np.array(r["p"]))) > 1e-6
                for r, (p, v0, lb) in zip(tr, qq)
            )
            val = sum(abs(v0 - r["value_b"]) > 1e-6 for r, (p, v0, lb) in zip(tr, qq))
            pos = sum(lb > 1e-8 for p, v0, lb in qq)
            assert (policy, val, pos) == tuple(
                z["targets"][a][k] for k in ("policy", "value", "positive_gain_lower")
            )
            counts["teacher_target_checks"] += len(qq)
        diffs = {a: [] for a in P["eligible"]}
        gg = {a: [] for a in contrasts}
        aliases = {}
        chosen = sel["lanes"][l]["choice"]
        if chosen != "K":
            selected.append(l)
        for seed in P["optimizer_seeds"]:
            ss = z["seeds"][str(seed)]
            vv = v["lanes"][l]["seeds"][str(seed)]
            d = RUN / "models" / l / str(seed)
            assert len({x["init_sha"] for x in ss.values()}) == 1 and all(
                x["steps"] == 32 for x in ss.values()
            )
            assert sha(d / "Q.bin") == sha(d / (chosen + ".bin"))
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
                if a != "Q":
                    m0, _, _ = numpy_forward(p, n, cal)
                    assert all(abs(m0[k] - ss[a]["calibration"][k]) < 2e-5 for k in m0)
                    counts["independent_calibration_loss_checks"] += 1
                if a in ("K", "Q"):
                    for r, p0, val in zip(te, pr, vals):
                        nn = nmap[l, seed, r["family"]]["arms"][
                            "B" if a == "K" else "Q"
                        ]
                        assert (
                            np.allclose(p0, nn["prior"], atol=2e-6, rtol=1e-4)
                            and abs(val - nn["value"]) < 2e-5
                        )
                        counts["numpy_native_inference_checks"] += 1
            for a in P["eligible"]:
                diffs[a].append(
                    (ss["K"]["calibration"]["loss"] - ss[a]["calibration"]["loss"])
                    / ss["K"]["calibration"]["loss"]
                )
            for a in contrasts:
                a0, ref = a.split("vs") if "vs" in a else (a, "K")
                gg[a].append((vv[ref]["loss"] - vv[a0]["loss"]) / vv[ref]["loss"])
        good = [a for a, ds in diffs.items() if min(ds) >= 0.01]
        assert (
            max(good, key=lambda a: st.mean(diffs[a])) if good else "K"
        ) == chosen and diffs == sel["lanes"][l]["gains"]
        for a in gg:
            a0, ref = a.split("vs") if "vs" in a else (a, "K")
            aliases[a] = all(
                sha(RUN / "models" / l / str(s) / (a0 + ".bin"))
                == sha(RUN / "models" / l / str(s) / (ref + ".bin"))
                for s in P["optimizer_seeds"]
            )
        gain[l] = {a: st.mean(ds) for a, ds in gg.items()}
        alias[l] = aliases
    for a in contrasts:
        active[a] = [l for l in gain if not alias[l][a]]
    oracle = {
        (z["lane"], z["family"]): {int(k): a for k, a in z["values"].items()}
        for z in read(D / "EXTERNAL142.json")["oracles"]
    }
    exact = C.defaultdict(lambda: C.defaultdict(C.Counter))
    nn_exact = C.defaultdict(lambda: C.defaultdict(C.Counter))
    rows = {(r["lane"], r["family"]): r for rs in data["test"].values() for r in rs}
    for k, vs in oracle.items():
        r = rows[k]
        assert set(vs) == set(r["legal"])
        best = max(vs.values())
        for a, q in [
            ("B", r["B"]),
            ("J", r["J"]),
            ("K", r["K"]),
            ("Ref", r["reference"]),
            *r["extra"].items(),
        ]:
            assert all(
                lo <= vs[m] <= hi for m, (lo, hi) in zip(q["legal"], q["bounds"])
            )
            if q["certificate"]:
                assert vs[q["best"]] == best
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
        cost = C.defaultdict(lambda: C.defaultdict(C.Counter))
        gate = read(D / "STOP142.json")["native"]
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
                cost[l][z["network"]].update(
                    moves=1,
                    evals=q["evals"],
                    cpu=cpu(q),
                    stops=int(q["stop"] == "approximate_halt"),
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
            cost={l: {k: dict(v) for k, v in a.items()} for l, a in cost.items()},
            complete_pair_scores=dict(scores),
        )

    return dict(
        active=active,
        aliases=alias,
        gains=gain,
        selected=selected,
        search_exact={k: {a: dict(z) for a, z in v.items()} for k, v in exact.items()},
        neural_exact={
            k: {a: dict(z) for a, z in v.items()} for k, v in nn_exact.items()
        },
        arenas={sp: game_summary(rs, sp) for sp, rs in games.items()},
        inference_parity=counts["numpy_native_inference_checks"],
    )
