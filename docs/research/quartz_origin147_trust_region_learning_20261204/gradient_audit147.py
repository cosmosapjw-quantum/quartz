from learning_audit147 import *


def check_log(z):
    gg, ga, aa, gz, zz = [z[k] for k in ("gg", "ga", "aa", "gz", "zz")]
    assert gg >= 0 and aa >= 0 and zz >= 0 and z["gamma"] >= 0
    assert z["conflict"] == (ga < 0)
    assert z["projected"] == (z["protected"] and ga < 0 and gg > 0)
    cf = min(0.0, ga) / gg if z["protected"] and gg > 0 else 0.0
    assert abs(z["coeff"] - cf) < 1e-12
    assert abs(gz - (ga - cf * gg)) < 2e-6 * max(1.0, abs(ga), gg)
    assert abs(zz - (aa - 2 * cf * ga + cf * cf * gg)) < 2e-6 * max(1.0, aa)
    assert z["rejected"] == (z["protected"] and z["trial_loss"] > z["base_loss"] + 1e-7)
    assert (
        abs(z["actual_loss"] - (z["base_loss"] if z["rejected"] else z["trial_loss"]))
        < 1e-7
    )
    if z["protected"]:
        assert z["actual_loss"] <= z["base_loss"] + 1e-7


def summarize(path):
    rows = [json.loads(x) for x in path.open()]
    by = C.defaultdict(list)
    for z in rows:
        check_log(z)
        by[z["arm"]].append(z)
    return rows, {
        a: dict(
            steps=len(rs),
            conflicts=sum(z["conflict"] for z in rs),
            projected=sum(z["projected"] for z in rs),
            rejected=sum(z["rejected"] for z in rs),
            root_increase=sum(z["actual_loss"] > z["before"] + 1e-7 for z in rs),
            mean_gamma=st.mean(z["gamma"] for z in rs),
            mean_relative_trial=st.mean(z["trial_loss"] - z["base_loss"] for z in rs),
            mean_actual_relative=st.mean(z["actual_loss"] - z["base_loss"] for z in rs),
        )
        for a, rs in by.items()
    }


def gradient_audit(data):
    t = read(D / "TRAIN147.json")
    p = RUN / "GRADIENT147.jsonl"
    assert sha(p) == t["gradient_sha"]
    rows, out = summarize(p)
    by = C.defaultdict(list)
    for z in rows:
        by[z["lane"], str(z["seed"]), z["arm"]].append(z)
    for l, z in t["lanes"].items():
        for seed, rs in z["seeds"].items():
            for a, ss in rs.items():
                zs = by[l, seed, a]
                assert len(zs) == ss["gradient_steps"]
                assert [x["step"] for x in zs] == list(range(len(zs)))
                assert (
                    sum(x["conflict"] for x in zs),
                    sum(x["rejected"] for x in zs),
                    sum(x["actual_loss"] > x["before"] + 1e-7 for x in zs),
                ) == (ss["conflicts"], ss["guard_reject"], ss["root_increase"])
    # Independently recompute complete G optimization for one actual lane from record
    # hashes and independently constructed root/aux loss; use original torch initial
    # parameter generator but not gradient146.step or its helper functions.
    import torch
    from model147 import Net, bytes_net

    torch.set_num_threads(1)

    def tensors(rs, n):
        x = torch.tensor([r[0] for r in rs], dtype=torch.float32)
        mask = torch.zeros(len(rs), n, dtype=torch.bool)
        y = torch.zeros(len(rs), n)
        for i, (_, legal, pp, _, _) in enumerate(rs):
            for j, q in zip(legal, pp):
                mask[i, j] = True
                y[i, j] += q
        return (
            x,
            mask,
            y,
            torch.tensor([r[3] for r in rs]),
            torch.tensor([r[4] for r in rs]),
        )

    def losses(net, rt, at):
        x, m, y, v, w = rt
        z, u = net(x)
        lp = torch.nn.functional.log_softmax(z.masked_fill(~m, -1e9), dim=1)
        R = (-(w * (lp * y).sum(1)).sum() + (w * (u - v).square()).sum()) / w.sum()
        x, m, y, v, w = at
        _, u = net(x)
        A = (w * (u - v).square()).sum() / w.sum()
        return R, A

    replay = {}
    for l in ("tictactoe", "hex5", "rapfi15"):
        tr = uniq(data["train"][l])
        au, ct, fam = getaux(tr)
        if not au:
            continue
        n = t["lanes"][l]["n_actions"]
        seed = P["optimizer_seeds"][0]
        recs = independent_records(tr, au, fam, "G")
        rt = tensors(recs[: len(tr)], n)
        at = tensors(recs[len(tr) :], n)
        torch.manual_seed(seed)
        net = Net(n)
        ps = list(net.parameters())
        assert (
            hashlib.sha256(bytes_net(net, n)).hexdigest()
            == t["lanes"][l]["seeds"][str(seed)]["G"]["init_sha"]
        )
        # Re-evaluate each trajectory from same stored inputs. Allow f32 rounding
        # difference; exact bit identity is not required for this separate expression.
        mismatch = 0
        maxloss = 0.0
        for z in by[l, str(seed), "G"]:
            R, A = losses(net, rt, at)
            g = torch.autograd.grad(R, ps)
            a = torch.autograd.grad(A, ps, allow_unused=True)
            u = [torch.zeros_like(p) if x is None else x for p, x in zip(ps, a)]
            g0 = torch.cat([x.double().flatten() for x in g])
            u0 = torch.cat([x.double().flatten() for x in u])
            cf = (
                min(0.0, float(g0 @ u0)) / float(g0 @ g0) if float(g0 @ g0) > 0 else 0.0
            )
            gg = float(at[-1].sum() / rt[-1].sum())
            d = [x + gg * (y - cf * x) for x, y in zip(g, u)]
            with torch.no_grad():
                orig = [p.clone() for p in ps]
                for p, x, y in zip(ps, orig, g):
                    p.copy_(x - P["lr"] * y)
                base = float(losses(net, rt, at)[0])
                for p, x, y in zip(ps, orig, d):
                    p.copy_(x - P["lr"] * y)
                trial = float(losses(net, rt, at)[0])
                reject = trial > base + 1e-7
                mismatch += reject != z["rejected"]
                if reject:
                    for p, x, y in zip(ps, orig, g):
                        p.copy_(x - P["lr"] * y)
                maxloss = max(
                    maxloss, abs(float(losses(net, rt, at)[0]) - z["actual_loss"])
                )
        raw = bytes_net(net, n)
        old = (RUN / "models" / l / str(seed) / "G.bin").read_bytes()
        err = float(
            np.max(
                np.abs(
                    np.frombuffer(raw[20:], dtype="<f4")
                    - np.frombuffer(old[20:], dtype="<f4")
                )
            )
        )
        replay[l] = dict(
            steps=P["epochs"],
            guard_disagreements=mismatch,
            max_root_loss_difference=maxloss,
            max_param_difference=err,
            scope="separate equivalent torch expression, float32 guard may flip at 1e-7 margin",
        )
        # The exact guard decisions near tolerance are not a correctness theorem;
        # record measured discrepancies without claiming bit parity.
        assert math.isfinite(err) and math.isfinite(maxloss)
    return dict(steps=len(rows), per_arm=out, replay=replay)


def balanced_audit():
    b = read(D / "BALANCED147.json")
    p = read(D / "BALANCED_PLAN147.json")
    assert len(p["train"]) == len(p["test"]) == 72

    def board(h):
        b = [0] * 9
        for i, a in enumerate(h):
            assert b[a] == 0
            b[a] = 1 if i % 2 == 0 else -1
        return tuple(b)

    assert len({board(z["history"]) for z in p["train"] + p["test"]}) == 144
    for s in ("train", "test"):
        assert C.Counter(z["label"] for z in p[s]) == {-1: 24, 0: 24, 1: 24}
        raw = RUN / f"balanced_{s}.jsonl"
        assert sha(raw) == b["raw"][s]
        rr = [json.loads(x) for x in raw.open()]
        assert len(rr) == 72
        for r, z in zip(rr, p[s]):
            assert r["history"] == z["history"]
            state = replay(GAMES["tictactoe"], r["history"])
            vs = minimax(state)
            assert vs == z["values"] and max(vs) == z["label"]
            assert r["x"] == independent_features("tictactoe", r["history"])
            receipt(r["receipt"], "tictactoe", r["history"])
            check_extra(r["receipt"])
            counts["balanced_receipts"] += 1
        assert sum(r["receipt"]["evals"] for r in rr) == b["teacher_evals"][s]
        if s == "test":
            te = rr
    testrows = [
        dict(
            x=r["x"],
            legal=r["legal"],
            reference=dict(
                empirical=r["receipt"]["empirical"], empirical_value=z["label"]
            ),
        )
        for r, z in zip(te, p["test"])
    ]
    for seed, rs in b["results"].items():
        for a, ss in rs.items():
            path = RUN / f"balanced_model_{seed}_{a}.bin"
            assert sha(path) == ss["model_sha"] == b["models"][path.name]
            _, prob, v = numpy_forward(path, 9, testrows)
            for k in (-1, 0, 1):
                ids = [i for i, z in enumerate(p["test"]) if z["label"] == k]
                cs = ss["classes"][str(k)]
                assert (
                    len(ids) == cs["n"] == 24
                    and abs(float(np.mean((v[ids] - k) ** 2)) - cs["mse"]) < 2e-5
                )
                assert (
                    abs(
                        st.mean(
                            sum(
                                q
                                for q, z in zip(prob[i], p["test"][i]["values"])
                                if z == k
                            )
                            for i in ids
                        )
                        - cs["optimal_mass"]
                    )
                    < 2e-5
                )
                counts["balanced_model_class_checks"] += 1
    path = RUN / "BALANCED_GRADIENT147.jsonl"
    assert sha(path) == b["gradient_sha"]
    rs, g = summarize(path)
    return dict(
        steps=len(rs),
        per_arm=g,
        models=len(b["models"]),
        teacher_evals=b["teacher_evals"],
        results=b["results"],
    )
