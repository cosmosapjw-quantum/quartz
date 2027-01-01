from learning_audit149 import *
from trust_audit149 import GRID, TOL
import numpy as np


def logistic_feature(z):
    return [
        z["proposed"],
        math.log10(max(z["slope"], 1e-12)),
        math.log10(max(z["dnorm"], 1e-12)),
        math.log10(max(z["curvature"], 1e-12)),
        math.log10(max(z["budget"], 1e-12)),
        z["aux_before"],
        z["inner_before"],
        math.log10(max(z["slope"] * z["proposed"], 1e-12)),
        z["root_scale"],
        z["gamma"],
    ]


def prediction(model, z):
    x = np.array(logistic_feature(z))
    w = np.array(model["weights"])
    v = w[0] + sum(w[1:] * (x - np.array(model["mean"])) / np.array(model["scale"]))
    p = 1 / (1 + math.exp(-min(40.0, max(-40.0, v))))
    support = all(
        l - 1e-10 <= a <= u + 1e-10 for a, l, u in zip(x, model["min"], model["max"])
    )
    return p, support


def history_audit():
    h = read(D / "HISTORY149.json")
    path = ROOT.parent / h["source_path"]
    assert sha(path) == h["source"] == read(D / "DRIFT149.json")["historical_trial_sha"]
    rows = [z for z in map(json.loads, path.open()) if z["arm"] == "K" and z["trials"]]
    X = np.array([logistic_feature(z) for z in rows])
    y = np.array([int(z["trials"][0][4]) for z in rows])
    m = h["model"]
    assert len(rows) == m["n"] == 555 and sum(y) == m["positive"] == 443
    assert np.allclose(X.mean(0), m["mean"], rtol=0, atol=1e-12) and np.allclose(
        np.maximum(X.std(0), 1e-8), m["scale"], rtol=0, atol=1e-12
    )
    A = np.column_stack(
        (np.ones(len(y)), (X - np.array(m["mean"])) / np.array(m["scale"]))
    )
    w = np.array(m["weights"])
    p = np.array([prediction(m, z)[0] for z in rows])
    grad = A.T @ (p - y) / len(y) + w * np.r_[0.001, np.full(X.shape[1], 0.1)]
    assert np.max(np.abs(grad)) < 1e-7
    cv = h["predictions"]
    assert len(cv) == len(rows)
    lookup = {(z["lane"], z["seed"], z["step"]): int(z["trials"][0][4]) for z in rows}
    assert len(lookup) == len(rows) and all(
        lookup[(z["lane"], z["seed"], z["step"])] == z["actual"] for z in cv
    )
    for f, ss in h["folds"].items():
        rs = [z for z in cv if group(z["lane"]) == f]
        assert len(rs) == ss["n"] and sum(z["actual"] for z in rs) == ss["positive"]
        assert (
            abs(st.mean((z["prob"] - z["actual"]) ** 2 for z in rs) - ss["brier"])
            < 1e-12
        )
        assert (
            sum(z["support"] and z["prob"] <= 0.5 and z["actual"] for z in rs)
            == ss["accepted_skipped"]
        )
        assert (
            sum(z["support"] and z["prob"] <= 0.5 and not z["actual"] for z in rs)
            == ss["rejected_skipped"]
        )
    return dict(
        n=len(rows), gradient_residual=float(np.max(np.abs(grad))), folds=h["folds"]
    )


def inner_audit(data):
    from external149 import c4

    d = read(D / "INNER_DECISION149.json")
    t = read(D / "TRAIN149.json")
    s = {}
    for l, rows in d["lanes"].items():
        tr, inner, aux, _, fam = part(data["train"][l])
        assert len(rows) == len(inner) == t["lanes"][l]["inner"]
        for i, (z, r) in enumerate(zip(rows, inner)):
            assert (
                z["index"] == i
                and z["family"] == r["family"]
                and z["history"] == r["history"]
                and z["legal"] == r["legal"]
            )
            old = r["teachers143"]["DV"]["bounds"]
            assert z["native_bounds"] == old
            bs = z["bounds"]
            assert all(a <= u <= v <= b for (a, b), (u, v) in zip(old, bs))
            assert z["informative"] == (max(x[0] for x in bs) > min(x[1] for x in bs))
            if z["source"] == "OpenSpiel exact minimax":
                v = minimax(replay(GAMES[l], z["history"]))
                assert bs == [[int(x)] * 2 for x in v]
            elif z["source"] == "Pons exact WDL":
                v = c4(r)
                assert v["status"] == "OK" and bs == [
                    [v["values"][str(a)]] * 2 for a in r["legal"]
                ]
            else:
                assert bs == old and z["source"] == "verified_native_interval"
        assert sum(z["informative"] for z in rows) == t["lanes"][l]["decision_rows"]
        s[l] = dict(
            rows=len(rows),
            informative=sum(z["informative"] for z in rows),
            sources=dict(C.Counter(z["source"] for z in rows)),
            reference_wall_ns=sum(z["reference_wall_ns"] for z in rows),
        )
    return d["lanes"], s


def audit_new(data):
    h = history_audit()
    inner, scope = inner_audit(data)
    model = read(D / "HISTORY149.json")["model"]
    t = read(D / "TRAIN149.json")
    p = RUN / "VALUE149.jsonl"
    assert sha(p) == t["value_sha"]
    rows = [z for z in map(json.loads, p.open()) if z["arm"] in ("H", "M")]
    groups = C.defaultdict(list)
    for z in rows:
        a = z["arm"]
        groups[z["lane"], str(z["seed"]), a].append(z)
        rt = z["root_trials"]
        assert 1 <= len(rt) <= 5 and [x[0] for x in rt] == GRID[: len(rt)]
        assert all(x[1] > z["before"] + TOL for x in rt[:-1]) and rt[-1] == [
            z["root_scale"],
            z["base_loss"],
        ]
        assert (
            z["base_loss"] <= z["before"] + TOL
            and abs(z["root_gain"] - max(0.0, z["before"] - z["base_loss"])) < 1e-12
        )
        assert (
            z["rho"] == 0.25
            and abs(z["budget"] - 0.25 * z["root_gain"]) < 1e-12
            and z["mode"] == a
        )
        tr = z["trials"]
        assert len(tr) <= 1 and not z["aux_trials"]
        if z["inner_before"] is None:
            assert (
                not tr
                and z["aux_scale"] == 0
                and z["actual_loss"] == z["base_loss"]
                and z["decision_count"] == 0
            )
            continue
        assert z["inner_gradients"] == z["aux_gradients"] == 1 and z["gamma"] > 0
        h0 = max(1e-8, z["curvature_scale_before"] * z["dnorm"])
        alpha = min(1.0, max(0.0, z["slope"] / h0))
        alpha = alpha if alpha >= 1e-8 else 0.0
        assert abs(z["curvature"] - h0) < 1e-12 and abs(z["proposed"] - alpha) < 1e-12
        if a == "H" and alpha > 0:
            pr, su = prediction(model, z)
            assert (
                abs(pr - z["historical_probability"]) < 1e-12
                and su == z["historical_support"]
            )
            assert z["historical_skip"] == (su and pr <= 0.5)
        else:
            assert z["historical_probability"] is None and not z["historical_skip"]
        assert bool(tr) == (alpha > 0 and not z["historical_skip"])
        ds = [r for r in inner[z["lane"]] if r["informative"]] if a == "M" else []
        assert z["decision_count"] == len(ds)
        if tr:
            aa, rr, av, vv, ok = tr[0]
            assert aa == alpha
            feasible = (
                rr <= z["base_loss"] + z["budget"] + TOL
                and av <= z["aux_before"] + TOL
                and vv <= z["inner_before"] + TOL
            )
            if ds:
                b = z["decision"]
                assert b["n"] == len(ds) and b["families"] == [r["family"] for r in ds]
                upp = []
                low = []
                for d, r in zip(b["delta"], ds):
                    assert len(d) == len(r["bounds"]) and abs(sum(d)) < 2e-6
                    # Native repeated action indices have identical per-move probability split.
                    for k in set(r["legal"]):
                        q = [d[i] for i, x in enumerate(r["legal"]) if x == k]
                        assert max(q) - min(q) < 1e-12
                    mid = [(u + l) / 2 for l, u in r["bounds"]]
                    rad = [(u - l) / 2 for l, u in r["bounds"]]
                    c = sum(x * y for x, y in zip(d, mid))
                    e = sum(abs(x) * y for x, y in zip(d, rad))
                    upp.append(c + e)
                    low.append(c - e)
                assert (
                    abs(st.mean(upp) - b["upper"]) < 1e-12
                    and abs(st.mean(low) - b["lower"]) < 1e-12
                )
                feasible = feasible and b["upper"] <= TOL
            else:
                assert z["decision"] is None
            assert ok == feasible
            obs = 2 * (vv - z["inner_before"] + alpha * z["slope"]) / (alpha * alpha)
            nxt = (
                0.5 * z["curvature_scale_before"]
                + 0.5 * min(1e3, max(1e-3, obs / z["dnorm"]))
                if z["dnorm"] > 1e-20
                else z["curvature_scale_before"]
            )
            assert abs(nxt - z["curvature_scale_after"]) < 1e-12
            if ok:
                assert (
                    z["aux_scale"] == alpha
                    and z["actual_loss"] == rr
                    and z["inner_after"] == vv
                    and z["aux_after"] == av
                )
        else:
            assert (
                z["decision"] is None
                and z["curvature_scale_after"] == z["curvature_scale_before"]
            )
        if not tr or not tr[0][4]:
            assert (
                z["aux_scale"] == 0
                and z["actual_loss"] == z["base_loss"]
                and z["inner_after"] == z["inner_before"]
                and z["aux_after"] == z["aux_before"]
            )
        assert (
            z["actual_loss"] <= z["before"] - 0.75 * z["root_gain"] + 2 * TOL
            and z["inner_after"] <= z["inner_before"] + TOL
            and z["aux_after"] <= z["aux_before"] + TOL
        )
    for l, stats in t["lanes"].items():
        for seed, rs in stats["seeds"].items():
            for a in ("H", "M"):
                z = groups[l, seed, a]
                m = rs[a]
                assert len(z) == m["value_steps"] == P["epochs"] and [
                    x["step"] for x in z
                ] == list(range(P["epochs"]))
                assert (
                    sum(x["aux_scale"] > 0 for x in z) == m["value_accepted"]
                    and sum(len(x["trials"]) for x in z) == m["value_trials"]
                )
                assert z[0]["curvature_scale_before"] == 1 and all(
                    x["curvature_scale_after"] == y["curvature_scale_before"]
                    for x, y in zip(z, z[1:])
                )
    summary = {}
    for a in ("H", "M"):
        rs = [z for z in rows if z["arm"] == a]
        elig = [z for z in rs if z["inner_before"] is not None]
        tr = [z for z in elig if z["trials"]]
        d = [z for z in tr if z["decision"] is not None]
        summary[a] = dict(
            steps=len(rs),
            eligible=len(elig),
            trials=len(tr),
            accepted=sum(z["aux_scale"] > 0 for z in elig),
            effective_accepted=sum(z["aux_scale"] >= 0.01 for z in elig),
            historical_skip=sum(z["historical_skip"] for z in elig),
            historical_ood=sum(z["historical_support"] is False for z in elig),
            decision_eligible=sum(z["decision_count"] > 0 for z in elig),
            decision_checked=len(d),
            decision_rejected=sum(z["decision"]["upper"] > TOL for z in d),
            decision_accept=sum(z["aux_scale"] > 0 for z in d),
            decision_upper_sum=sum(
                z["decision"]["upper"] for z in d if z["aux_scale"] > 0
            ),
            inner_gain=sum(z["inner_before"] - z["inner_after"] for z in elig),
            aux_gain=sum(z["aux_before"] - z["aux_after"] for z in elig),
            step_cpu_ns=sum(z["step_cpu_ns"] for z in rs),
        )
    return dict(
        history=h,
        inner=scope,
        steps=len(rows),
        per_arm=summary,
        scope="Verified every actual H/M pre-trial prediction and acceptance equation, exact source and box upper/lower recomputation from recorded policy deltas. Not independent full H/M optimizer replay; original L/K independently replayed.",
    )


def exact_prior(data):
    oracle = {
        (z["lane"], z["family"]): {int(k): a for k, a in z["values"].items()}
        for z in read(D / "EXTERNAL149.json")["oracles"]
    }
    out = {}
    for l in sorted({l for l, _ in oracle}):
        seen = allkeys(
            data["train"][l] + data["calibration"][l] + data["acceptance"][l]
        )
        rs = uniq(data["test"][l], seen)
        rr = [r for r in rs if (l, r["family"]) in oracle]
        n = rs[0]["n_actions"]
        assert rr
        zz = {}
        for a in P["arms"]:
            per = []
            for seed in P["optimizer_seeds"]:
                _, pr, v = numpy_forward(
                    RUN / "models" / l / str(seed) / (a + ".bin"), n, rr
                )
                for r, p in zip(rr, pr):
                    vs = oracle[l, r["family"]]
                    opt = max(vs.values())
                    per.append(
                        dict(
                            regret=opt - sum(q * vs[m] for q, m in zip(p, r["legal"])),
                            greedy=opt
                            - vs[r["legal"][max(range(len(p)), key=lambda i: p[i])]],
                            state_value=opt,
                        )
                    )
            zz[a] = dict(
                n=len(rr),
                seeded_n=len(per),
                prior_regret=st.mean(x["regret"] for x in per),
                greedy_regret=st.mean(x["greedy"] for x in per),
            )
        out[l] = zz
    return out


def late_audit(data):
    p = read(D / "LATE_BALANCED149.json")
    plans = read(D / "LATE_BALANCED_PLAN149.json")
    probes = read(D / "PROBE149.json")
    out = {}
    for l, z in p["lanes"].items():
        if plans[l]["status"] != "PASS":
            out[l] = plans[l]
            continue
        q = plans[l]
        assert all(k in z and z[k] == v for k, v in q.items())
        src = next(r for r in probes["results"] if r["lane"] == l)
        lookup = {r["family"]: r for r in src["rows"]}
        raw = {r["family"]: r for r in map(json.loads, (RUN / src["raw"]).open())}

        def key(h):
            s = replay(GAMES[l], h)
            return str(s), s.current_player()

        seen = set()
        fs = set()
        for sp in ("train", "calibration", "acceptance", "test"):
            for r in data[sp][l]:
                seen.add(key(r["history"]))
                fs.add(tuple(r["x"]))
                for pair in r["teachers143"]["DV"]["expansion145"]["pairs"]:
                    for j in ("exact", "ordinary"):
                        v = pair[j]
                        seen.add(key(r["history"] + v["suffix_ids"]))
                        fs.add(tuple(v["x"]))
        for r in q["train"] + q["test"]:
            x = raw[r["family"]]
            assert (
                x["history"] == r["history"]
                and r["label"] == lookup[r["family"]]["state_value"]
                and x["x"] == independent_features(l, r["history"])
            )
            b = key(r["history"])
            f = tuple(x["x"])
            assert b not in seen and f not in fs
            seen.add(b)
            fs.add(f)
        for sp in ("train", "test"):
            assert C.Counter(r["label"] for r in q[sp]) == {
                i: q["per_class"] for i in q["classes"]
            }
        rs = [raw[r["family"]] for r in q["test"]]
        rows0 = [
            dict(
                x=r["x"],
                legal=r["legal"],
                reference=dict(
                    empirical=r["PB"]["empirical"],
                    empirical_value=lookup[r["family"]]["state_value"],
                ),
            )
            for r in rs
        ]
        n = rs[0]["n_actions"]
        for seed, arms in z["result"].items():
            for a, v in arms.items():
                path = RUN / f"late_model_{l}_{seed}_{a}.bin"
                assert sha(path) == v["model_sha"] == p["models"][path.name]
                _, prob, value = numpy_forward(path, n, rows0)
                for j in q["classes"]:
                    ii = [
                        i
                        for i, r in enumerate(rs)
                        if lookup[r["family"]]["state_value"] == j
                    ]
                    m = st.mean((value[i] - j) ** 2 for i in ii)
                    reg = st.mean(
                        j
                        - sum(
                            p0 * lookup[rs[i]["family"]]["values"][str(m)]
                            for p0, m in zip(prob[i], rs[i]["legal"])
                        )
                        for i in ii
                    )
                    assert (
                        abs(m - v["classes"][str(j)]["mse"]) < 2e-5
                        and abs(reg - v["classes"][str(j)]["prior_expected_regret"])
                        < 2e-5
                    )
                    counts["late_model_class_checks"] += 1
        out[l] = z
    return dict(lanes=out, model_paths=len(p["models"]))
