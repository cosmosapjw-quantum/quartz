"""Independent receipt, model, source, training control and exact decision audit."""

from checkpoint150 import *
import collections as C, statistics as st, numpy as np

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin149_decision_learning_20261204")
)
sys.path.insert(0, str(ROOT / "scripts/research"))
import search_audit149 as old
import learning_audit149 as la
from metrics150 import load, group
from core150 import rowcheck, lean, trace
from external150 import replay, pyspiel, minimax, c4
from probe150 import validate_receipts, fit, accept, summary, ARMS, cpu
from quartz_mutation_harness_v20 import credit

P = read(D / "PLAN150.json")
TOL = 1e-7
counts = C.Counter()
G = old.GAMES


def receipt(q, l, h):
    old.receipt(q, l, h)
    old.check_extra(q)
    counts["native"] += 1


def cost(q):
    return cpu(q)


def panel_audit():
    data = {}
    out = {}
    for sp, n in (("train", 48), ("calibration", 16), ("acceptance", 16), ("test", 16)):
        rows, man = load(sp)
        assert len(rows) == 23 * n and all(
            z["status"] == "PASS" for z in man["results"]
        )
        by = C.defaultdict(list)
        stats = C.defaultdict(C.Counter)
        logs = C.defaultdict(list)
        for r in rows:
            l = r["lane"]
            by[l].append(r)
            c = stats[l]
            rowcheck(r)
            c["roots"] += 1
            for a, q in r["teachers143"].items():
                receipt(q, l, r["history"])
                c[a + "_evals"] += q["evals"]
            c.update(old.capture(r))
            c.update(old.interior(r))
            d, v = r["teachers143"]["DV"], r["teachers143"]["LE"]
            c["DV_payload_bytes"] += len(json.dumps(d, separators=(",", ":")).encode())
            c["LE_payload_bytes"] += len(json.dumps(v, separators=(",", ":")).encode())
            for z in r["trajectory142"]:
                receipt(z["receipt"], l, z["history"])
            if r["reference"] is not None:
                receipt(r["reference"], l, r["history"])
            for p in r["pairs143"]:
                a, b = p["arms"]["DV"], p["arms"]["LE"]
                for q in (a, b):
                    receipt(q, l, r["history"])
                c["timing_pairs"] += 1
                for k, q in (("DV", a), ("LE", b)):
                    c[k + "_cpu"] += cost(q)
                    c[k + "_export_cpu"] += q["export_cpu_ns"]
                    c[k + "_wall"] += (
                        q["wall_ns"]
                        + q["audit_wall_ns"]
                        + q["export_wall_ns"]
                        + q["encoding_wall_ns"]
                    )
                logs[l].append(
                    0.5
                    * (
                        math.log(max(1, cost(b)) / max(1, cost(a)))
                        + math.log(
                            (
                                b["wall_ns"]
                                + b["audit_wall_ns"]
                                + b["export_wall_ns"]
                                + b["encoding_wall_ns"]
                            )
                            / (
                                a["wall_ns"]
                                + a["audit_wall_ns"]
                                + a["export_wall_ns"]
                                + a["encoding_wall_ns"]
                            )
                        )
                    )
                )
            # Keep consumed data only, after full check.
            for k in ("pairs143", "trajectory142"):
                r.pop(k, None)
            r["teachers143"].pop("DV")
            for k in ("B", "reference"):
                if r[k] is not None:
                    r[k] = {
                        x: r[k][x]
                        for x in (
                            "empirical",
                            "empirical_value",
                            "legal",
                            "best",
                            "bounds",
                            "certificate",
                        )
                    }
            q = r["teachers143"]["LE"]
            r["teachers143"]["LE"] = {
                k: q[k] for k in ("bounds", "expansion145", "evals")
            }
        for l, rs in by.items():
            assert sorted(r["family"] for r in rs) == P[sp + "_seeds"]
        data[sp] = by
        out[sp] = {
            l: dict(c, log_ratio=st.mean(logs[l]) if logs[l] else None)
            for l, c in stats.items()
        }
        print("AUDIT_PANEL", sp, len(rows), flush=True)
    return data, out


def keys(r, z=None):
    v = z or r
    return tuple(np.asarray(v["x"], dtype=np.float32)), tuple(
        r["history_debug"] + (z["suffix"] if z else [])
    )


def allkeys(rs):
    fs = set()
    hs = set()
    for r in rs:
        for z in [None] + [
            p[k]
            for p in r["teachers143"]["LE"]["expansion145"]["pairs"]
            for k in ("exact", "ordinary")
        ]:
            x, y = keys(r, z)
            fs.add(x)
            hs.add(y)
    return fs, hs


def uniq(rs, seen=None):
    f, h = (set(), set()) if seen is None else (set(seen[0]), set(seen[1]))
    out = []
    for r in rs:
        x, y = keys(r)
        if x not in f and y not in h:
            out.append(r)
            f.add(x)
            h.add(y)
    return out


def aux(rs, seen=None):
    fs, hs = (set(), set()) if seen is None else (set(seen[0]), set(seen[1]))
    out = []
    fam = C.Counter()
    c = C.Counter(raw=0)
    for r in rs:
        x, y = keys(r)
        fs.add(x)
        hs.add(y)
    for r in rs:
        for p in r["teachers143"]["LE"]["expansion145"]["pairs"]:
            c["raw"] += 1
            x, y = keys(r, p["exact"])
            u, v = keys(r, p["ordinary"])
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
    return out, dict(c), fam


def part(rs):
    i0 = [r for r in rs if (r["family"] - P["train_seeds"][0]) % 4 == 0]
    inner = uniq(i0)
    seen = allkeys(i0)
    tr = uniq([r for r in rs if (r["family"] - P["train_seeds"][0]) % 4 != 0], seen)
    a, c, fam = aux(tr, seen)
    return tr, inner, a, c, fam


def records(rs, au, fam, a):
    r = [
        (z["x"], z["legal"], z["B"]["empirical"], z["B"]["empirical_value"], 1.0)
        for z in rs
    ]
    if a in ("J", "E", "X", "P", "S", "S5", "R", "L", "K", "M", "H2", "DX", "EA", "XA"):
        for root, pair in au:
            z = pair["ordinary" if a == "J" else "exact"]
            p = z["empirical"]
            if a == "P":
                p = z["policy_exact"]
            elif a == "S":
                p = [0.75 * x + 0.25 * y for x, y in zip(p, z["policy_exact"])]
            elif a == "S5":
                p = [0.5 * x + 0.5 * y for x, y in zip(p, z["policy_exact"])]
            v = z["value_empirical"] if a in ("J", "E", "EA") else z["value_exact"]
            r.append((z["x"], z["legal"], p, v, P["aux_beta"] / fam[root["family"]]))
    return r


def digest_rows(rs):
    return hashlib.sha256(
        json.dumps(rs, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def groups(rows):
    out = []
    for r in rows:
        ids = sorted(set(r["legal"]))
        bs = []
        for m in ids:
            v = [x for a, x in zip(r["legal"], r["bounds"]) if a == m]
            bs.append([st.mean(x[0] for x in v), st.mean(x[1] for x in v)])
        if max(a for a, b in bs) > min(b for a, b in bs):
            out.append(
                dict(
                    kind=r["kind"],
                    family=r["family"],
                    history=r["history"],
                    source=r["source"],
                    ids=ids,
                    lower=[x[0] for x in bs],
                    upper=[x[1] for x in bs],
                    weight=r["weight"],
                )
            )
    return out


def labels_check(l, rs, inner, au, fam, rec):
    def roots(expected, actual):
        assert len(expected) == len(actual)
        for r, z in zip(expected, actual):
            assert (
                r["family"] == z["family"]
                and r["history"] == z["history"]
                and r["legal"] == z["legal"]
                and r["x"] == z["x"]
                and z["weight"] == 1.0
            )
            oldb = r["teachers143"]["LE"]["bounds"]
            assert oldb == z["native_bounds"]
            b = z["bounds"]
            assert all(a <= x <= y <= c for (a, c), (x, y) in zip(oldb, b))
            if z["source"] == "OpenSpiel exact":
                assert b == [[int(v)] * 2 for v in minimax(replay(G[l], r["history"]))]
            elif z["source"] == "Pons exact":
                q = c4(r)
                assert q["status"] == "OK" and b == [
                    [q["values"][str(a)]] * 2 for a in r["legal"]
                ]
            else:
                assert z["source"] == "native sound intervals" and b == oldb
            counts["decision_source_roots"] += 1

    roots(rs, rec["fit"][: len(rs)])
    roots(inner, rec["inner"])
    assert len(rec["fit"]) == len(rs) + len(au)
    for (r, p), z in zip(au, rec["fit"][len(rs) :]):
        v = p["exact"]
        assert (
            z["kind"] == "aux"
            and z["history"] == r["history"] + v["suffix_ids"]
            and z["x"] == v["x"]
            and z["legal"] == v["legal"]
            and z["family"] == r["family"]
        )
        assert z["weight"] == P["aux_beta"] / fam[r["family"]] and z["bounds"] == [
            [y, y] if y is not None else [-1, v["value_exact"]]
            for y in v["child_exact"]
        ]
        counts["decision_source_aux"] += 1
    assert (
        groups(rec["fit"]) == rec["fit_info"]
        and groups(rec["inner"]) == rec["inner_info"]
    )


def quality(data):
    t = read(D / "TRAIN150.json")
    v = read(D / "VALIDATE150.json")
    f = read(D / "FREEZE150.json")
    sel = read(D / "SELECTION150.json")
    dd = read(D / "INNER_DECISION150.json")
    assert f["binary_sha"] == sha(RUN / "mcts_demo150") and all(
        sha(D / k) == h for k, h in f["sources"].items()
    )
    assert (
        len(f["model_hashes"]) == 23 * 2 * (len(P["arms"]) + 1)
        and f["model_hashes"] == t["model_hashes"]
    )
    for p, h in f["model_hashes"].items():
        assert sha(RUN / p) == h
    nr, _ = load("neural")
    nmap = {(r["lane"], r["_opt"], r["family"]): r for r in nr}
    for r in nr:
        for q in r["arms"].values():
            receipt(q["search"], r["lane"], r["history"])
    oracle = {
        (z["lane"], z["family"]): {int(k): a for k, a in z["values"].items()}
        for z in read(D / "EXTERNAL150.json")["oracles"]
    }
    gain = {}
    active = C.defaultdict(list)
    exact = {}
    selected = {}
    fit0 = {}
    contrasts = (
        ("J", "B"),
        ("E", "J"),
        ("X", "E"),
        ("P", "X"),
        ("S", "P"),
        ("S5", "S"),
        ("D", "B"),
        ("R", "D"),
        ("L", "R"),
        ("K", "L"),
        ("M", "K"),
        ("H2", "K"),
        ("DG", "D"),
        ("DT", "DG"),
        ("DX", "K"),
        ("EA", "BA"),
        ("XA", "EA"),
        ("Q", "B"),
    )
    for l, z in t["lanes"].items():
        all0 = data["train"][l]
        tr, inner, au, ct, fam = part(all0)
        cal = uniq(data["calibration"][l], allkeys(all0))
        seen = allkeys(all0 + data["calibration"][l] + data["acceptance"][l])
        te = uniq(data["test"][l], seen)
        at, ctt, _ = aux(te, seen)
        assert [r["family"] for r in tr] == z["fit_families"] and [
            r["family"] for r in inner
        ] == z["inner_families"]
        assert (
            len(tr) == z["rows"]
            and len(inner) == z["inner"]
            and ct == z["aux"]
            and ctt == v["lanes"][l]["aux"]
            and len(te) == v["lanes"][l]["test"]
        )
        assert digest_rows(records(inner, [], {}, "B")) == z["inner_sha"]
        assert len(set(x["evals"] for x in z["teacher"].values())) == 1
        rr = {a: records(tr, au, fam, a) for a in P["arms"]}
        for a, r in rr.items():
            assert z["targets"][a] == dict(
                rows=len(r), weight=sum(x[-1] for x in r), sha256=digest_rows(r)
            )
            counts["teacher_targets"] += len(r)
        assert (
            rr["E"] == rr["EA"]
            and rr["X"] == rr["XA"] == rr["DX"] == rr["K"] == rr["H2"] == rr["M"]
            and rr["D"] == rr["DG"] == rr["DT"] == rr["B"] == rr["BA"]
        )
        rec = dd["lanes"][l]
        labels_check(l, tr, inner, au, fam, rec)
        assert (
            len(rec["fit_info"]) == z["fit_decision_rows"]
            and len(rec["inner_info"]) == z["inner_decision_rows"]
        )
        fit0[l] = (tr, inner, au, fam, rec)
        n = z["n_actions"]
        gg = C.defaultdict(list)
        er = C.defaultdict(list)
        chosen = sel["lanes"][l]["choice"]
        selected[l] = chosen
        diffs = {a: {b: [] for b in ("B", "J", "E")} for a in P["eligible"]}
        inner_ref = [dict(x=r["x"], legal=r["legal"], reference=r["B"]) for r in inner]
        for seed in P["optimizer_seeds"]:
            ss = z["seeds"][str(seed)]
            vv = v["lanes"][l]["seeds"][str(seed)]
            d = RUN / "models" / l / str(seed)
            assert len({x["init_sha"] for x in ss.values()}) == 1 and all(
                x["steps"] == P["epochs"] for x in ss.values()
            )
            assert sha(d / "Q.bin") == sha(d / (chosen + ".bin"))
            for a in P["arms"] + ["Q"]:
                p = d / (a + ".bin")
                m, pr, vs = la.numpy_forward(p, n, te)
                assert all(abs(m[k] - vv[a][k]) < 2e-5 for k in m)
                counts["numpy_model"] += 1
                am = la.aux_metric(p, n, at)
                assert la.close_metrics(am, vv[a]["interior_exact"])
                if a != "Q":
                    assert sha(p) == ss[a]["model_sha"]
                    for rrs, expected in (
                        (cal, ss[a]["calibration"]),
                        (inner_ref, ss[a]["inner"]),
                    ):
                        m0, _, _ = la.numpy_forward(p, n, rrs)
                        assert all(abs(m0[k] - expected[k]) < 2e-5 for k in m0)
                for r, p0, val in zip(te, pr, vs):
                    k = (l, r["family"])
                    if k in oracle:
                        vals = oracle[k]
                        best = max(vals.values())
                        er[a].append(
                            best - sum(q * vals[m] for q, m in zip(p0, r["legal"]))
                        )
                    if a in ("B", "Q"):
                        nn = nmap[l, seed, r["family"]]["arms"][a]
                        assert (
                            np.allclose(p0, nn["prior"], atol=2e-6, rtol=1e-4)
                            and abs(val - nn["value"]) < 2e-5
                        )
                        counts["numpy_native_inference"] += 1
                        if k in oracle:
                            er[a + "_mcts"].append(best - vals[nn["search"]["best"]])
            for a in P["eligible"]:
                for b in ("B", "J", "E"):
                    diffs[a][b].append(
                        (ss[b]["calibration"]["loss"] - ss[a]["calibration"]["loss"])
                        / ss[b]["calibration"]["loss"]
                    )
            for a, b in contrasts:
                gg[a + "vs" + b].append((vv[b]["loss"] - vv[a]["loss"]) / vv[b]["loss"])
        good = [
            a
            for a, ds in diffs.items()
            if min(ds["B"]) >= 0.01 and min(ds["J"]) >= 0 and min(ds["E"]) >= 0
        ]
        assert (
            max(good, key=lambda a: st.mean(diffs[a]["B"])) if good else "B"
        ) == chosen and diffs == sel["lanes"][l]["gains"]
        gain[l] = {a: st.mean(v) for a, v in gg.items()}
        for a, b in contrasts:
            if any(
                f["model_hashes"][f"models/{l}/{s}/{a}.bin"]
                != f["model_hashes"][f"models/{l}/{s}/{b}.bin"]
                for s in P["optimizer_seeds"]
            ):
                active[a + "vs" + b].append(l)
        if er:
            exact[l] = {a: dict(n=len(x), regret=st.mean(x)) for a, x in er.items()}
    return dict(gain=gain, active=dict(active), selected=selected, exact=exact), fit0


def rootcheck(z):
    rt = z["root_trials"]
    grid = [1.0, 0.5, 0.25, 0.125, 0.0]
    assert [x[0] for x in rt] == grid[: len(rt)] and 1 <= len(rt) <= 5
    assert all(x[1] > z["before"] + TOL for x in rt[:-1]) and rt[-1] == [
        z["root_scale"],
        z["base_loss"],
    ]
    assert (
        z["base_loss"] <= z["before"] + TOL
        and abs(z["root_gain"] - max(0.0, z["before"] - z["base_loss"])) < 1e-12
    )
    assert (
        abs(z["budget"] - z["rho"] * z["root_gain"]) < 1e-12
        and z["actual_loss"] <= z["before"] - (1 - z["rho"]) * z["root_gain"] + 2 * TOL
    )


def boxcheck(z, rows):
    assert z["n"] == len(rows) == len(z["delta"])
    if not rows:
        return
    up = []
    lo = []
    w = []
    for d, r in zip(z["delta"], rows):
        assert len(d) == len(r["ids"]) and abs(sum(d)) < 2e-6
        # Recompute with independent midpoint/radius algebra.
        l, u = r["lower"], r["upper"]
        m = [(a + b) / 2 for a, b in zip(l, u)]
        rad = [(b - a) / 2 for a, b in zip(l, u)]
        s = sum(x * y for x, y in zip(d, m))
        r0 = sum(abs(x) * y for x, y in zip(d, rad))
        up.append(s + r0)
        lo.append(s - r0)
        w.append(r["weight"])
    assert abs(sum(x * y for x, y in zip(up, w)) / sum(w) - z["upper"]) < 2e-6
    assert abs(sum(x * y for x, y in zip(lo, w)) / sum(w) - z["lower"]) < 2e-6


def control_audit(fit0):
    t = read(D / "TRAIN150.json")
    h = read(D / "HISTORY150.json")
    history = h["model"]
    by = C.defaultdict(list)
    summ = {}
    for p, k in (
        ("DIRECT150.jsonl", "direct_sha"),
        ("VALUE150.jsonl", "value_sha"),
        ("TRUST150.jsonl", "trust_sha"),
    ):
        assert sha(RUN / p) == t[k]
    from historical150 import lookup, score, feature, family, bin_key, aggregate

    # Reconstruct historical model from hash-locked actual train-only trials.
    rr = {}
    for cycle, src in h["sources"].items():
        path = Path(src["path"])
        assert sha(path) == src["sha"]
        rr[cycle] = [
            z for z in map(json.loads, path.open()) if z["arm"] == "K" and z["trials"]
        ]
    assert len(rr["148"]) == 555 and len(rr["149"]) == 736
    glob = st.mean(aggregate(rr["148"], score))
    assert abs(glob - history["global_mean"]) < 1e-15
    for k, b in history["bins"].items():
        x = [z for z in rr["148"] if family(z["lane"]) + ":" + bin_key(z) == k]
        v = aggregate(x, score)
        est = (sum(v) + 4 * glob) / (len(v) + 4)
        y = [z for z in rr["149"] if family(z["lane"]) + ":" + bin_key(z) == k]
        res = aggregate(y, lambda z: score(z) - est)
        assert (
            abs(est - b["estimate"]) < 1e-15
            and len(v) == b["fit_groups"]
            and len(res) == b["cal_groups"]
        )
        if res:
            assert (
                abs(est + min(res) - b["lower"]) < 1e-15
                and abs(est + max(res) - b["upper"]) < 1e-15
            )
    for kind, path in (
        ("direct", "DIRECT150.jsonl"),
        ("value", "VALUE150.jsonl"),
        ("trust", "TRUST150.jsonl"),
    ):
        rows = [json.loads(x) for x in (RUN / path).open()]
        c = C.defaultdict(C.Counter)
        for z in rows:
            a = z["arm"]
            rootcheck(z)
            by[z["lane"], str(z["seed"]), a, kind].append(z)
            q = c[a]
            q["steps"] += 1
            if kind == "direct":
                rec = fit0[z["lane"]][-1]
                f0 = rec["fit_info"]
                i0 = rec["inner_info"]
                assert z["fit_rows"] == len(f0) and z["inner_rows"] == len(i0)
                q["eligible"] += bool(f0)
                q["accepted"] += z["scale"] > 0
                q["trials"] += len(z["trials"])
                q["step_cpu_ns"] += z["step_cpu_ns"]
                q["trial_cpu_ns"] += z["trial_cpu_ns"]
                tr = z["trials"]
                assert [x["alpha"] for x in tr] == [1.0, 0.5, 0.25, 0.125][: len(tr)]
                for x in tr:
                    boxcheck(x["fit"], f0)
                    if i0:
                        boxcheck(x["inner"], i0)
                    else:
                        assert x["inner"] is None
                    ok = (
                        x["root"] <= z["base_loss"] + z["budget"] + TOL
                        and x["objective"] <= z["objective_before"] + TOL
                        and x["fit"]["upper"] <= TOL
                        and (x["inner"] is None or x["inner"]["upper"] <= TOL)
                        and (x["aux"] is None or x["aux"] <= z["aux_before"] + TOL)
                    )
                    assert x["ok"] == ok
                    q["fit_reject"] += x["fit"]["upper"] > TOL
                    q["inner_reject"] += (
                        x["inner"] is not None and x["inner"]["upper"] > TOL
                    )
                assert not any(x["ok"] for x in tr[:-1])
                if tr and tr[-1]["ok"]:
                    x = tr[-1]
                    assert (
                        z["scale"] == x["alpha"]
                        and z["actual_loss"] == x["root"]
                        and z["objective_after"] == x["objective"]
                    )
                    q["fit_upper_sum"] += x["fit"]["upper"]
                    q["inner_upper_sum"] += x["inner"]["upper"] if x["inner"] else 0
                else:
                    assert (
                        z["scale"] == 0
                        and z["actual_loss"] == z["base_loss"]
                        and z["objective_after"] == z["objective_before"]
                    )
            elif kind == "value":
                q["eligible"] += z["inner_before"] is not None
                q["accepted"] += z["aux_scale"] > 0
                q["trials"] += len(z["trials"])
                q["skip"] += z["historical_skip"]
                q["ood"] += z["historical_support"] is False
                q["step_cpu_ns"] += z["step_cpu_ns"]
                q["trial_cpu_ns"] += z["trial_cpu_ns"]
                if z["inner_before"] is None:
                    assert not z["trials"] and z["actual_loss"] == z["base_loss"]
                    continue
                if z["mode"] != "L":
                    alpha = min(
                        1.0,
                        max(
                            0.0,
                            z["slope"]
                            / max(1e-8, z["curvature_scale_before"] * z["dnorm"]),
                        ),
                    )
                    alpha = alpha if alpha >= 1e-8 else 0
                    assert abs(alpha - z["proposed"]) < 1e-12
                    if z["mode"] == "H2" and alpha > 0:
                        assert (
                            lookup(history, z["lane"], z) == z["historical"]
                            and z["historical_skip"] == z["historical"]["skip"]
                        )
                    assert len(z["trials"]) <= 1 and bool(z["trials"]) == (
                        alpha > 0 and not z["historical_skip"]
                    )
                assert (
                    z["inner_after"] <= z["inner_before"] + TOL
                    and z["aux_after"] <= z["aux_before"] + TOL
                )
                for x in z["trials"]:
                    a0, r, aux0, v, ok = x
                    v0 = (
                        r <= z["base_loss"] + z["budget"] + TOL
                        and aux0 <= z["aux_before"] + TOL
                        and v <= z["inner_before"] + TOL
                    )
                    if z["mode"] == "M" and z["decision"] is not None:
                        v0 = v0 and z["decision"]["upper"] <= TOL
                    assert ok == v0
                if z["trials"] and z["trials"][-1][4]:
                    assert (
                        z["aux_scale"] == z["trials"][-1][0]
                        and z["actual_loss"] == z["trials"][-1][1]
                    )
                else:
                    assert z["aux_scale"] == 0 and z["actual_loss"] == z["base_loss"]
            else:
                q["accepted"] += z["aux_scale"] > 0
                assert z["aux_after"] is None or z["aux_after"] <= z["aux_before"] + TOL
        summ[kind] = {a: dict(v) for a, v in c.items()}
    for l, x in t["lanes"].items():
        for seed, arms in x["seeds"].items():
            for a, z in arms.items():
                for k in ("direct", "value", "trust"):
                    rs = by[l, seed, a, k]
                    assert len(rs) == z[k + "_steps"] and [
                        x["step"] for x in rs
                    ] == list(range(len(rs)))
                rs = by[l, seed, a, "direct"]
                assert z["direct_accept"] == sum(r["scale"] > 0 for r in rs) and z[
                    "direct_trials"
                ] == sum(len(r["trials"]) for r in rs)
    return summ


def game_check(g):
    l = g["lane"]
    s = replay(G[l], g["history"][: g["initial_plies"]]) if l in G else None
    for i, m in enumerate(g["moves"]):
        q = m["receipt"]
        h = g["history"][: g["initial_plies"] + i]
        assert q["best"] == g["history"][g["initial_plies"] + i]
        receipt(q, l, h)
        assert m["network"] == ("Q" if m["player"] == g["candidate_player"] else "B")
        if s is not None:
            assert not s.is_terminal() and list(s.legal_actions()) == q["legal"]
            s.apply_action(q["best"])
    if s is not None:
        assert s.is_terminal() == g["terminal"]
        if s.is_terminal():
            assert (
                int(s.returns()[0 if g["candidate_player"] == 1 else 1])
                == g["candidate_wdl"]
            )
    return (
        "censored"
        if g["candidate_wdl"] is None
        else "win"
        if g["candidate_wdl"] == 1
        else "loss"
        if g["candidate_wdl"] == -1
        else "draw"
    )


def games_audit():
    a, _ = load("arena")
    b, _ = load("arena_native")
    t = read(D / "TRAIN150.json")
    s = read(D / "SELECTION150.json")
    out = {}
    diagnostic = {}
    exact = C.defaultdict(lambda: C.defaultdict(list))
    oracle = {
        (z["lane"], z["family"]): {int(k): a for k, a in z["values"].items()}
        for z in read(D / "EXTERNAL150.json")["oracles"]
    }
    for sp, rs in (("arena", a), ("arena_native", b)):
        by = C.defaultdict(C.Counter)
        active = C.Counter()
        total = C.Counter()
        for g in rs:
            k = game_check(g)
            by[g["lane"]][k] += 1
            total[k] += 1
            if sp == "arena" and s["lanes"][g["lane"]]["choice"] != "B":
                active[k] += 1
        out[sp] = dict(
            total=dict(total),
            active=dict(active),
            lanes={l: dict(x) for l, x in by.items()},
        )
    for z in read(D / "DIAGNOSTIC150.json")["results"]:
        l, a, b, seed = z["lane"], z["arm"], z["reference"], z["opt"]
        k = a + "vs" + b
        assert z["models"] == {
            x: t["model_hashes"][f"models/{l}/{seed}/{m}.bin"]
            for x, m in (("B", b), ("Q", a))
        }
        assert z["models"]["B"] != z["models"]["Q"]
        for sp, f in z["files"].items():
            assert (
                sha(RUN / f["raw"]) == f["sha"]
                and sha(RUN / f["stderr"]) == f["stderr_sha"]
            )
            rs = [json.loads(x) for x in (RUN / f["raw"]).open()]
            assert len(rs) == f["rows"]
            if sp == "arena":
                q = diagnostic.setdefault(k, C.Counter())
                for g in rs:
                    q[game_check(g)] += 1
            else:
                for r in rs:
                    for x, q in r["arms"].items():
                        receipt(q["search"], l, r["history"])
                        if (l, r["family"]) in oracle:
                            v = oracle[l, r["family"]]
                            exact[k][x].append(max(v.values()) - v[q["search"]["best"]])
    return (
        out,
        {k: dict(v) for k, v in diagnostic.items()},
        {
            k: {a: dict(n=len(r), regret=st.mean(r)) for a, r in v.items()}
            for k, v in exact.items()
        },
    )


def probe_audit():
    refs = {}
    for sp in ("probe_cal", "probe_accept", "probe_test"):
        rows, _ = load(sp)
        man = read(D / f"{sp.upper()}150.json")
        assert man["source"] == sha(D / f"RUN_{sp.upper()}150.json")
        raw = {(r["lane"], r["family"]): r for r in rows}
        assert len(raw) == len(man["rows"])
        for z in man["rows"]:
            r = raw[z["lane"], z["family"]]
            l = r["lane"]
            p = validate_receipts(r, ARMS)
            assert p == z["prefix"]
            v = z["values"]
            if v is not None:
                if l in ("tictactoe", "hex5"):
                    assert v == list(map(int, minimax(replay(G[l], r["history"]))))
                else:
                    q = c4(r)
                    assert q["status"] == "OK" and v == [
                        q["values"][str(a)] for a in r["legal"]
                    ]
                counts["probe_exact"] += 1
            for a, q in r["arms"].items():
                receipt(q, l, r["history"])
                assert (
                    z["arms"][a]["calls"] == q["evals"]
                    and z["arms"][a]["cpu_ns"] == cost(q)
                    and z["arms"][a]["best"] == q["best_index"]
                )
                if v is not None:
                    assert (
                        all(a <= x <= b for x, (a, b) in zip(v, q["bounds"]))
                        and z["arms"][a]["regret"] == max(v) - v[q["best_index"]]
                    )
        refs[sp] = man["rows"]
    cal = read(D / "ROUTE_CAL150.json")
    route = read(D / "ROUTE150.json")
    assert (
        cal["source"] == sha(D / "PROBE_CAL150.json")
        and fit(refs["probe_cal"]) == cal["lanes"]
    )
    assert (
        route["calibration"] == sha(D / "ROUTE_CAL150.json")
        and route["acceptance"] == sha(D / "PROBE_ACCEPT150.json")
        and accept(cal["lanes"], refs["probe_accept"]) == route["lanes"]
    )
    rows, _ = load("probe_route")
    raw = {(r["lane"], r["family"]): r for r in rows}
    p = read(D / "PROBE150.json")
    assert p["route_sha"] == sha(D / "ROUTE150.json")
    for z in p["rows"]:
        r = raw[z["lane"], z["family"]]
        q = r["arms"]["PR"]
        receipt(q, r["lane"], r["history"])
        v = z["values"]
        assert z["arms"]["PR"]["calls"] == q["evals"] and z["arms"]["PR"][
            "cpu_ns"
        ] == cost(q)
        assert (
            z["arms"]["PR"]["best"] == q["best_index"]
            and z["arms"]["PR"]["chosen"] == q["purchase"]["chosen"]
        )
        if v is not None:
            assert z["arms"]["PR"]["regret"] == max(v) - v[q["best_index"]]
    for l in G:
        a = [r for r in p["rows"] if r["lane"] == l]
        assert all(summary(a, k) == p["summary"][l]["all"][k] for k in (*ARMS, "PR"))
    return p["summary"], route["lanes"]


def balanced_audit(data):
    b = read(D / "BALANCED150.json")
    plans = read(D / "BALANCED_PLAN150.json")
    raw = {}
    ref = {}
    for sp in ("probe_cal", "probe_test"):
        rs, _ = load(sp)
        raw.update({(r["lane"], r["family"]): r for r in rs})
        ref.update(
            {
                (r["lane"], r["family"]): r
                for r in read(D / f"{sp.upper()}150.json")["rows"]
            }
        )
    for l, z in b["lanes"].items():
        p = plans[l]
        if p["status"] != "PASS":
            assert z == p
            continue
        assert z["plan"] == p
        seen = set()
        features = set()

        def key(h):
            s = replay(G[l], h)
            return str(s), s.current_player()

        for sp in data:
            for r in data[sp][l]:
                seen.add(key(r["history"]))
                features.add(tuple(r["x"]))
                for q in r["teachers143"]["LE"]["expansion145"]["pairs"]:
                    for t in ("exact", "ordinary"):
                        v = q[t]
                        seen.add(key(r["history"] + v["suffix_ids"]))
                        features.add(tuple(v["x"]))
        for sp in ("fit", "test"):
            assert C.Counter(r["value"] for r in p[sp]) == {
                k: p["per_class"] for k in p["classes"]
            }
            for r in p[sp]:
                k = (l, r["family"])
                v = raw[k]
                assert r["history"] == v["history"] and r["value"] == max(
                    ref[k]["values"]
                )
                x, y = key(r["history"]), tuple(v["x"])
                assert x not in seen and y not in features
                seen.add(x)
                features.add(y)
                assert np.allclose(
                    v["x"], old.independent_features(l, r["history"]), atol=1e-6, rtol=0
                )
        rows = [raw[l, r["family"]] for r in p["test"]]
        n = rows[0]["n_actions"]
        rr = [
            dict(
                x=r["x"],
                legal=r["legal"],
                reference=dict(
                    empirical=r["arms"]["P0"]["empirical"],
                    empirical_value=max(ref[l, r["family"]]["values"]),
                ),
            )
            for r in rows
        ]
        for seed, arms in z["result"].items():
            for a, q in arms.items():
                f = RUN / f"balanced150_{l}_{seed}_{a}.bin"
                assert sha(f) == q["model_sha"] == b["models"][f.name]
                _, pr, v = la.numpy_forward(f, n, rr)
                for cls in p["classes"]:
                    ix = [
                        i
                        for i, r in enumerate(rows)
                        if max(ref[l, r["family"]]["values"]) == cls
                    ]
                    mse = st.mean((v[i] - cls) ** 2 for i in ix)
                    reg = st.mean(
                        cls
                        - sum(
                            x * y
                            for x, y in zip(pr[i], ref[l, rows[i]["family"]]["values"])
                        )
                        for i in ix
                    )
                    assert (
                        abs(mse - q["classes"][str(cls)]["mse"]) < 2e-5
                        and abs(reg - q["classes"][str(cls)]["prior_regret"]) < 2e-5
                    )
                    counts["balanced_model_class"] += 1
    return b


def profiles():
    h = read(D / "PROFILE150.json")
    for z in h["results"]:
        for p, d in z["files"].items():
            assert sha(RUN / p) == d
        if z["status"] != "PASS":
            continue
        rs = [
            json.loads(x)
            for x in (RUN / "heaptrack" / z["lane"] / z["arm"] / "raw.jsonl").open()
            if x.startswith("{")
        ]
        assert len(rs) == 4
        for r in rs:
            receipt(r["receipt"], z["lane"], r["history"])
    for z in h["parity"]:
        l = z["lane"]

        def get(a):
            return [
                json.loads(x)
                for x in (RUN / "heaptrack" / l / a / "raw.jsonl").open()
                if x.startswith("{")
            ]

        for a, b in zip(get("DV"), get("LE")):
            assert a["history"] == b["history"]
            lean(a["receipt"], b["receipt"])
    return h


from x1150 import x, arms


def x1():
    ct = C.Counter()

    def call(h, z, a, b, c, m=None, spec=""):
        x.replay(h, z, a, b, c, m, spec)
        ct["receipts"] += 1
        ct["nn"] += c.get("physical", 0)
        ct["fresh"] += c.get("extra_queries", 0)
        ct["logical"] += c.get("logical133", 0)

    f = read(RUN / "x1_leaf150.json")
    for r in f:
        h = r["h"]
        b = r["budget"]
        for a, (z, c) in r["results"].items():
            call(h, z, a, b, c)
            assert (
                x.outcome(z, c, r["continuations"][str(z["best"])]["wdl"], b)
                == r["outcomes"][a]
            )
        for k, v in r["continuations"].items():
            hh = h + [int(k)]
            for z, c in v["receipts"]:
                assert x.e.terminal(hh) is None
                call(hh, z, "N", x.P["continuation_budget"], c)
                hh.append(z["best"])
            term = x.e.terminal(hh)
            assert hh == v["history"] and term in (-1, 0)
            assert v["wdl"] == (0 if term == 0 else 1 if (len(hh) - len(h)) % 2 else -1)
    p = read(RUN / "x1_memory150.json")
    mems = {}
    for a, v in p["results"].items():
        m = {}
        z, c = v["first"]
        call(p["start"], z, "M0300", p["budget"], c, m, v["spec"])
        if v["reset"]:
            m = {}
        zz, cc = v["second"]
        call(p["h"], zz, "N", p["budget"], cc, m, v["spec"])
        assert cc.get("extra_queries", 0) == cc.get("logical133", 0) == 0
        mems[a] = zz["ec"]
    assert mems["Mretain"] == 5 and mems["Mall"] == mems["Mreset"] == 9
    return dict(
        counts=dict(ct),
        memory=mems,
        fixtures=[
            {
                "h": r["h"],
                "N": r["outcomes"]["N"]["nn"],
                "Z": r["outcomes"]["Z138"]["nn"],
            }
            for r in f
        ],
    )


def nn7():
    n = read(D / "NN7_150.json")
    e = read(D / "ENGINES150.json")
    out = {}
    for k, z in n["results"].items():
        assert sha(e["external"][k]["path"]) == z["model_sha"]
        if z["status"] != "PASS":
            out[k] = dict(status=z["status"], error=z["error"])
            continue
        assert len(z["games"]) == 2 and {r["x_black"] for r in z["games"]} == {
            True,
            False,
        }
        for r in z["games"]:
            board = [0] * 49
            pl = 1
            for i in n["opening"]["moves"]:
                assert board[i] == 0
                board[i] = pl
                pl = -pl
            win = 0

            def won(m, player):
                x, y = divmod(m, 7)
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    c = 1
                    for sign in (-1, 1):
                        i, j = x + sign * dx, y + sign * dy
                        while 0 <= i < 7 and 0 <= j < 7 and board[i * 7 + j] == player:
                            c += 1
                            i += sign * dx
                            j += sign * dy
                    if c >= 4:
                        return True
                return False

            for j, q in enumerate(r["moves"]):
                assert win == 0 and not q.get("illegal") and not q.get("server_restart")
                m = q["best"]
                assert 0 <= m < 49 and board[m] == 0
                assert q["side"] == ("X" if ((pl == 1) == r["x_black"]) else "Y")
                board[m] = pl
                if won(m, pl):
                    win = pl
                    assert j == len(r["moves"]) - 1
                pl = -pl
                counts["nn7_moves"] += 1
            assert win or all(board)
            score = 0.5 if not win else float((win == 1) == r["x_black"])
            assert score == r["x_score"]
            for a in ("X", "Y"):
                ms = [q for q in r["moves"] if q["side"] == a]
                assert r["agg"][a]["moves"] == len(ms) and r["agg"][a]["rows"] == sum(
                    q["rows"] for q in ms
                )
            counts["nn7_games"] += 1
        out[k] = dict(
            status="PASS",
            games=2,
            score=st.mean(r["x_score"] for r in z["games"]),
            rows={a: sum(r["agg"][a]["rows"] for r in z["games"]) for a in ("X", "Y")},
        )

    return out


def main():
    data, s = panel_audit()
    q, fit0 = quality(data)
    print("MODEL AUDIT", dict(counts), flush=True)
    ctrl = control_audit(fit0)
    games, diag, diag_exact = games_audit()
    pr, route = probe_audit()
    balanced = balanced_audit(data)
    prof = profiles()
    xx = x1()
    nn = nn7()
    print("CONTROL AUDIT", ctrl, "PROBE", pr, flush=True)
    w = read(D / "MATHHARNESS150.json")
    p = w["seq150_proposal"]
    before = p["masses"].copy()
    assert not p["events"]

    def blocks(v):
        z = C.defaultdict(list)
        for l, a in v.items():
            z[group(l)].append(a)
        return {k: st.mean(a) for k, a in z.items()}

    cost0 = blocks({l: -x["log_ratio"] for l, x in s["test"].items()})
    assert credit(p, "lean_export", "LE", "DV", cost0, sha(D / "RUN_TEST150.json"))
    types = (
        ("J", "B", "ordinary_states"),
        ("E", "J", "exact_state_selection"),
        ("X", "E", "same_state_exact_value"),
        ("P", "X", "same_state_exact_policy"),
        ("S", "P", "soft_support"),
        ("S5", "S", "soft_half"),
        ("D", "B", "stable_root"),
        ("R", "D", "relaxed_trust"),
        ("L", "R", "inner_grid"),
        ("K", "L", "inner_one_shot"),
        ("M", "K", "paired_regret_guard"),
        ("H2", "K", "historical_net_proxy"),
        ("DG", "D", "direct_gradient"),
        ("DT", "DG", "entropy_tilt"),
        ("DX", "K", "direct_combined"),
        ("EA", "BA", "adam_raw_aux"),
        ("XA", "EA", "adam_exact_label"),
    )
    b0 = {}
    for a, b, k in types:
        key = a + "vs" + b
        z = blocks({l: q["gain"][l][key] for l in q["active"].get(key, [])})
        if z:
            assert credit(p, k, a, b, z, sha(D / "VALIDATE150.json"))
            b0[key] = z
    t = read(D / "TRAIN150.json")
    learner = {}
    for a, b, k in (
        ("K", "L", "COST_K"),
        ("H2", "K", "PRICE150"),
        ("DG", "D", "DG_COST"),
    ):
        ds = {}
        for l, z in t["lanes"].items():
            if (
                a == "DG"
                and not z["fit_decision_rows"]
                or a != "DG"
                and not z["aux"]["retained"]
            ):
                continue
            ds[l] = st.mean(
                math.log(v[b]["train_cpu_ns"] / v[a]["train_cpu_ns"])
                for v in z["seeds"].values()
            )
        z = blocks(ds)
        if z:
            assert credit(p, "learner_cost_only", k, b, z, sha(D / "TRAIN150.json"))
            learner[k] = z
    # Exact prior regret credit on new independent test, only distinct models and source.
    exact = {}
    for a, b in (("DG", "D"), ("DT", "DG"), ("DX", "K")):
        z = blocks(
            {
                l: v[b]["regret"] - v[a]["regret"]
                for l, v in q["exact"].items()
                if l in q["active"].get(a + "vs" + b, [])
            }
        )
        if z:
            assert credit(
                p, "exact_prior_decision", a, b, z, sha(D / "EXTERNAL150.json")
            )
            exact[a + "vs" + b] = z
    # Proof+ordinary is a genuinely executed finite computation, evaluate all exact rows.
    pp = {
        l: v["all"]["PP"]["net"]
        for l, v in pr.items()
        if v["all"]["PP"]["exact"] >= 8 and v["all"]["PP"]["proof_nodes"] > 0
    }
    if pp:
        assert credit(
            p, "resource_purchase_net", "PROOF150", "P0", pp, sha(D / "PROBE150.json")
        )
    rr = {
        l: v["all"]["PR"]["net"]
        for l, v in pr.items()
        if route[l]["config"] != "P0:P0" and v["all"]["PR"]["exact"] >= 8
    }
    if rr:
        assert credit(
            p, "resource_purchase_net", "ROUTE150", "P0", rr, sha(D / "PROBE150.json")
        )
    assert sum(w["bank"].values()) == 16384
    out = dict(
        counts=dict(counts),
        independent_counts=dict(old.counts),
        native_execution_receipts=counts["native"],
        panels=s,
        quality=q,
        control=ctrl,
        games=games,
        diagnostic=diag,
        diagnostic_mcts_exact=diag_exact,
        probe=pr,
        route=route,
        balanced=balanced,
        profile=prof,
        x1=xx,
        nn7=nn,
        cost_blocks=cost0,
        teacher_blocks=b0,
        learner_cost=learner,
        exact_prior_credit=exact,
        proof_net=pp,
        route_net=rr,
        weight_before=before,
        weight_after=p["masses"],
        credits=len(p["events"]),
        blocks=sum(e["n"] for e in p["events"]),
        scope="Actual fresh native receipt and lean parity, independent rules/typed facts and NumPy model losses/targets, actual direct finite guard and independent box arithmetic, historical source fit, exact probe and route actual deployment, actual independent late balanced prior and engines. Diagnostic and historical strengths excluded.",
    )
    write(D / "AUDIT150.json", out)
    write(D / "MATHHARNESS150.json", w)
    print(
        "AUDIT150",
        counts,
        "OLD",
        dict(old.counts),
        "WEIGHTS",
        before,
        p["masses"],
        flush=True,
    )


if __name__ == "__main__":
    main()
