from learning_audit149 import *
from trust_audit149 import GRID, TOL


def check_value(z):
    rt = z["root_trials"]
    assert [x[0] for x in rt] == GRID[: len(rt)] and 1 <= len(rt) <= 5
    assert all(x[1] > z["before"] + TOL for x in rt[:-1]) and rt[-1] == [
        z["root_scale"],
        z["base_loss"],
    ]
    assert (
        z["base_loss"] <= z["before"] + TOL
        and abs(z["root_gain"] - max(0.0, z["before"] - z["base_loss"])) < 1e-12
    )
    assert z["rho"] == 0.25 and abs(z["budget"] - 0.25 * z["root_gain"]) < 1e-12
    assert z["arm"] == z["mode"] and z["arm"] in ("K", "L") and z["step_cpu_ns"] >= 0
    tr = z["trials"]
    assert not z["aux_trials"]
    if z["inner_before"] is None:
        assert (
            z["aux_gradients"] == z["inner_gradients"] == 0
            and not tr
            and z["actual_loss"] == z["base_loss"]
            and z["aux_scale"] == 0
        )
        return
    assert z["aux_gradients"] == 1 and z["gamma"] > 0
    assert (
        z["inner_after"] <= z["inner_before"] + TOL
        and z["aux_after"] <= z["aux_before"] + TOL
    )
    assert (
        z["actual_loss"] <= z["base_loss"] + z["budget"] + TOL
        and z["actual_loss"] <= z["before"] + 2 * TOL
    )
    assert z["actual_loss"] <= z["before"] - 0.75 * z["root_gain"] + 2 * TOL

    def ok(x):
        return (
            x[1] <= z["base_loss"] + z["budget"] + TOL
            and x[2] <= z["aux_before"] + TOL
            and x[3] <= z["inner_before"] + TOL
        )

    assert all(x[4] == ok(x) for x in tr) and not any(x[4] for x in tr[:-1])
    if tr and tr[-1][4]:
        assert (
            tr[-1][:4]
            == [z["aux_scale"], z["actual_loss"], z["aux_after"], z["inner_after"]]
            and not z["rejected"]
        )
    else:
        assert (
            z["aux_scale"] == 0
            and z["actual_loss"] == z["base_loss"]
            and z["aux_after"] == z["aux_before"]
            and z["inner_after"] == z["inner_before"]
            and z["rejected"] == bool(tr)
        )
    if z["arm"] == "L":
        assert (
            z["inner_gradients"] == 0
            and [x[0] for x in tr] == GRID[: len(tr)]
            and len(tr) <= 4
            and z["curvature_scale_after"] == z["curvature_scale_before"]
        )
        if not tr[-1][4]:
            assert len(tr) == 4
    else:
        assert z["inner_gradients"] == 1 and z["dnorm"] >= 0 and len(tr) <= 1
        h = max(1e-8, z["curvature_scale_before"] * z["dnorm"])
        a = min(1.0, max(0.0, z["slope"] / h))
        a = a if a >= 1e-8 else 0.0
        assert abs(z["curvature"] - h) < 1e-12 and abs(z["proposed"] - a) < 1e-12
        assert bool(tr) == (a > 0)
        if tr:
            assert tr[0][0] == a
            c = 2 * (tr[0][3] - z["inner_before"] + a * z["slope"]) / (a * a)
            assert abs(z["observed_curvature"] - c) <= 1e-12 * max(1.0, abs(c))
            nxt = (
                0.5 * z["curvature_scale_before"]
                + 0.5 * min(1e3, max(1e-3, c / z["dnorm"]))
                if z["dnorm"] > 1e-20
                else z["curvature_scale_before"]
            )
            assert abs(nxt - z["curvature_scale_after"]) < 1e-12
        else:
            assert z["curvature_scale_after"] == z["curvature_scale_before"]


def audit_value(data):
    t = read(D / "TRAIN149.json")
    path = RUN / "VALUE149.jsonl"
    assert sha(path) == t["value_sha"]
    rows = [json.loads(x) for x in path.open() if json.loads(x)["arm"] in ("L", "K")]
    by = C.defaultdict(list)
    out = C.defaultdict(list)
    for z in rows:
        check_value(z)
        by[z["lane"], str(z["seed"]), z["arm"]].append(z)
        out[z["arm"]].append(z)
    for l, z in t["lanes"].items():
        for seed, rs in z["seeds"].items():
            for a, ss in rs.items():
                if a in ("H", "M"):
                    continue
                v = by[l, seed, a]
                assert len(v) == ss["value_steps"] and [x["step"] for x in v] == list(
                    range(len(v))
                )
                assert ss["value_accepted"] == sum(
                    x["aux_scale"] > 0 for x in v
                ) and ss["value_trials"] == sum(len(x["trials"]) for x in v)
                if v:
                    assert v[0]["curvature_scale_before"] == 1 and all(
                        x["curvature_scale_after"] == y["curvature_scale_before"]
                        for x, y in zip(v, v[1:])
                    )
    summary = {}
    for a, rs in out.items():
        elig = [z for z in rs if z["inner_before"] is not None]
        gain = sum(z["inner_before"] - z["inner_after"] for z in elig)
        ns = sum(z["step_cpu_ns"] for z in rs)
        summary[a] = dict(
            steps=len(rs),
            eligible=len(elig),
            accepted=sum(z["aux_scale"] > 0 for z in elig),
            effective_accepted=sum(z["aux_scale"] >= 0.01 for z in elig),
            rejected=sum(z["rejected"] for z in elig),
            abstained=sum(not z["trials"] for z in elig),
            partial=sum(0 < z["aux_scale"] < 1 for z in elig),
            trials=sum(len(z["trials"]) for z in rs),
            root_trials=sum(len(z["root_trials"]) for z in rs),
            inner_gradients=sum(z["inner_gradients"] for z in rs),
            aux_gradients=sum(z["aux_gradients"] for z in rs),
            root_increase=sum(z["actual_loss"] > z["before"] + 2 * TOL for z in rs),
            inner_gain=gain,
            aux_gain=sum(z["aux_before"] - z["aux_after"] for z in elig),
            step_cpu_ns=ns,
            inner_gain_per_cpu_s=gain / max(1, ns) * 1e9,
            mean_scale=st.mean(z["aux_scale"] for z in elig) if elig else None,
        )
    # Independent complete actual trajectories on 3 active lanes, direct tensor and loss expressions.
    import torch
    from model149 import Net, bytes_net

    torch.set_num_threads(1)

    def tensor(rs, n):
        x = torch.tensor([r[0] for r in rs], dtype=torch.float32)
        mask = torch.zeros(len(rs), n, dtype=torch.bool)
        y = torch.zeros(len(rs), n)
        for i, (_, legal, p, _, _) in enumerate(rs):
            for j, v in zip(legal, p):
                mask[i, j] = True
                y[i, j] += v
        return (
            x,
            mask,
            y,
            torch.tensor([r[3] for r in rs], dtype=torch.float32),
            torch.tensor([r[4] for r in rs], dtype=torch.float32),
        )

    def rloss(net, t):
        x, m, y, v, w = t
        z, u = net(x)
        return (
            -(
                w
                * (
                    y * torch.nn.functional.log_softmax(z.masked_fill(~m, -1e9), dim=1)
                ).sum(1)
            ).sum()
            / w.sum()
            + (w * (u - v).square()).sum() / w.sum()
        )

    def aloss(net, t):
        x, m, y, v, w = t
        _, u = net(x)
        return (w * (u - v).square()).sum() / w.sum()

    replays = {}
    for l in ("tictactoe", "hex5", "rapfi15"):
        tr, inner, au, _, fam = part(data["train"][l])
        if not au:
            continue
        n = t["lanes"][l]["n_actions"]
        seed = P["optimizer_seeds"][0]
        rs = independent_records(tr, au, fam, "L")
        rt = tensor(rs[: len(tr)], n)
        at = tensor(rs[len(tr) :], n)
        it = tensor(independent_records(inner, [], {}, "B"), n)
        for a in ("L", "K"):
            torch.manual_seed(seed)
            net = Net(n)
            ps = list(net.parameters())
            curv = 1.0
            diff = 0
            loss_err = 0.0
            inner_err = 0.0
            assert (
                hashlib.sha256(bytes_net(net, n)).hexdigest()
                == t["lanes"][l]["seeds"][str(seed)][a]["init_sha"]
            )
            for z in by[l, str(seed), a]:
                R = rloss(net, rt)
                g = torch.autograd.grad(R, ps)
                orig = [p.detach().clone() for p in ps]
                with torch.no_grad():
                    for k in GRID:
                        for p, x, y in zip(ps, orig, g):
                            p.copy_(x - (P["lr"] * k) * y)
                        rb = float(rloss(net, rt))
                        if rb <= float(R.detach()) + TOL:
                            break
                    base = [p.detach().clone() for p in ps]
                budget = 0.25 * max(0.0, float(R.detach()) - rb)
                A = aloss(net, at)
                u = torch.autograd.grad(A, ps, allow_unused=True)
                delta = [
                    torch.zeros_like(p)
                    if v is None
                    else (P["lr"] * float(at[-1].sum() / rt[-1].sum())) * v
                    for p, v in zip(ps, u)
                ]
                V = rloss(net, it)
                vb = float(V.detach())
                a0 = float(A.detach())
                if a == "K":
                    g = torch.autograd.grad(V, ps)
                    g0 = torch.cat([x.double().flatten() for x in g])
                    d0 = torch.cat([x.double().flatten() for x in delta])
                    s = float(g0 @ d0)
                    dn = float(d0 @ d0)
                    h = max(1e-8, curv * dn)
                    scale = min(1.0, max(0.0, s / h))
                    scale = scale if scale >= 1e-8 else 0.0
                    scales = [scale] if scale > 0 else []
                else:
                    scales = GRID[:-1]
                m0 = 0.0
                rr = rb
                vv = vb
                with torch.no_grad():
                    for m in scales:
                        for p, x, y in zip(ps, base, delta):
                            p.copy_(x - m * y)
                        r0 = float(rloss(net, rt))
                        a1 = float(aloss(net, at))
                        v0 = float(rloss(net, it))
                        if a == "K" and dn > 1e-20:
                            curv = 0.5 * curv + 0.5 * min(
                                1e3, max(1e-3, 2 * (v0 - vb + m * s) / (m * m * dn))
                            )
                        if (
                            r0 <= rb + budget + TOL
                            and a1 <= a0 + TOL
                            and v0 <= vb + TOL
                        ):
                            m0 = m
                            rr = r0
                            vv = v0
                            break
                    if m0 == 0:
                        for p, x in zip(ps, base):
                            p.copy_(x)
                diff += k != z["root_scale"] or abs(m0 - z["aux_scale"]) > 1e-6
                loss_err = max(loss_err, abs(rr - z["actual_loss"]))
                inner_err = max(inner_err, abs(vv - z["inner_after"]))
            old = (RUN / "models" / l / str(seed) / (a + ".bin")).read_bytes()
            err = float(
                np.max(
                    np.abs(
                        np.frombuffer(bytes_net(net, n)[20:], dtype="<f4")
                        - np.frombuffer(old[20:], dtype="<f4")
                    )
                )
            )
            assert all(math.isfinite(x) for x in (err, loss_err, inner_err))
            replays[l + ":" + a] = dict(
                steps=P["epochs"],
                scale_disagreements=diff,
                max_root_loss_error=loss_err,
                max_inner_loss_error=inner_err,
                max_param_error=err,
                scope="independent equivalent float expression, report rather than hide finite precision discrepancies",
            )
    return dict(steps=len(rows), per_arm=summary, replay=replays)
