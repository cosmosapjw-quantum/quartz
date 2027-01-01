from learning_audit149 import *

GRID = [1.0, 0.5, 0.25, 0.125, 0.0]
TOL = 1e-7


def check_trial(z):
    rt = z["root_trials"]
    assert 1 <= len(rt) <= 5 and [v[0] for v in rt] == GRID[: len(rt)]
    assert (
        all(v[1] > z["before"] + TOL for v in rt[:-1])
        and rt[-1][1] <= z["before"] + TOL
    )
    assert rt[-1] == [z["root_scale"], z["base_loss"]]
    assert abs(z["root_gain"] - max(0.0, z["before"] - z["base_loss"])) < 1e-12
    assert (
        z["rho"] == (0.25 if z["arm"] == "R" else 0.0)
        and abs(z["budget"] - z["rho"] * z["root_gain"]) < 1e-12
    )
    at = z["aux_trials"]
    if not at:
        assert (
            z["aux_before"] is None
            and z["aux_after"] is None
            and z["gamma"] == 0
            and z["aux_scale"] == 0
            and z["actual_loss"] == z["base_loss"]
        )
    else:
        assert (
            z["arm"] in ("T", "R")
            and z["gamma"] > 0
            and 1 <= len(at) <= 5
            and [v[0] for v in at] == GRID[: len(at)]
        )
        ok = lambda v: (
            v[1] <= z["base_loss"] + z["budget"] + TOL and v[2] <= z["aux_before"] + TOL
        )
        assert all(not ok(v) for v in at[:-1]) and ok(at[-1])
        assert at[-1] == [z["aux_scale"], z["actual_loss"], z["aux_after"]]
    assert z["actual_loss"] <= z["before"] - (1 - z["rho"]) * z["root_gain"] + 2 * TOL


def audit_trials(path):
    rows = [json.loads(x) for x in path.open()]
    by = C.defaultdict(list)
    for z in rows:
        check_trial(z)
        by[z["arm"]].append(z)
    return rows, {
        a: dict(
            steps=len(rs),
            aux_eligible=sum(bool(z["aux_trials"]) for z in rs),
            accepted=sum(z["aux_scale"] > 0 for z in rs),
            partial=sum(0 < z["aux_scale"] < 1 for z in rs),
            root_backtracks=sum(z["root_scale"] < 1 for z in rs),
            root_zero=sum(z["root_scale"] == 0 for z in rs),
            root_trials=sum(len(z["root_trials"]) for z in rs),
            aux_trials=sum(len(z["aux_trials"]) for z in rs),
            root_increase=sum(z["actual_loss"] > z["before"] + TOL * 2 for z in rs),
            mean_scale=st.mean(z["aux_scale"] for z in rs),
            mean_root_gain=st.mean(z["before"] - z["actual_loss"] for z in rs),
            mean_aux_gain=st.mean(
                z["aux_before"] - z["aux_after"]
                for z in rs
                if z["aux_before"] is not None
            )
            if any(z["aux_trials"] for z in rs)
            else None,
        )
        for a, rs in by.items()
    }


def main_audit(data):
    t = read(D / "TRAIN149.json")
    p = RUN / "TRUST149.jsonl"
    assert sha(p) == t["trust_sha"]
    rows, summary = audit_trials(p)
    by = C.defaultdict(list)
    for z in rows:
        by[z["lane"], str(z["seed"]), z["arm"]].append(z)
    for l, x in t["lanes"].items():
        for seed, rs in x["seeds"].items():
            for a, ss in rs.items():
                zs = by[l, seed, a]
                assert len(zs) == ss["trust_steps"] and [z["step"] for z in zs] == list(
                    range(len(zs))
                )
                assert ss["aux_accepted"] == sum(z["aux_scale"] > 0 for z in zs) and ss[
                    "aux_partial"
                ] == sum(0 < z["aux_scale"] < 1 for z in zs)
                assert ss["root_backtracks"] == sum(z["root_scale"] < 1 for z in zs)
                assert ss["root_trials"] == sum(
                    len(z["root_trials"]) for z in zs
                ) and ss["aux_trials"] == sum(len(z["aux_trials"]) for z in zs)
    # Independently re-execute the same finite-grid control with a different expression.
    import torch
    from model149 import Net, bytes_net

    torch.set_num_threads(1)

    def tensor(rs, n):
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
            torch.tensor([r[3] for r in rs], dtype=torch.float32),
            torch.tensor([r[4] for r in rs], dtype=torch.float32),
        )

    def root(net, t):
        x, m, y, v, w = t
        z, u = net(x)
        lp = torch.nn.functional.log_softmax(z.masked_fill(~m, -1e9), dim=1)
        return (
            -(w * (lp * y).sum(1)).sum() / w.sum()
            + (w * (u - v).square()).sum() / w.sum()
        )

    def aux(net, t):
        x, m, y, v, w = t
        _, u = net(x)
        return (w * (u - v).square()).sum() / w.sum()

    out = {}
    for l in ("tictactoe", "hex5", "rapfi15"):
        tr, inner, au, _, fam = part(data["train"][l])
        if not au:
            continue
        n = t["lanes"][l]["n_actions"]
        seed = P["optimizer_seeds"][0]
        for a in ("T", "R"):
            rr = independent_records(tr, au, fam, a)
            rt = tensor(rr[: len(tr)], n)
            at = tensor(rr[len(tr) :], n)
            torch.manual_seed(seed)
            net = Net(n)
            ps = list(net.parameters())
            mismatches = 0
            error = 0.0
            assert (
                hashlib.sha256(bytes_net(net, n)).hexdigest()
                == t["lanes"][l]["seeds"][str(seed)][a]["init_sha"]
            )
            for rec in by[l, str(seed), a]:
                v = root(net, rt)
                g = torch.autograd.grad(v, ps)
                orig = [p.detach().clone() for p in ps]
                with torch.no_grad():
                    for k in GRID:
                        for p, x, y in zip(ps, orig, g):
                            p.copy_(x - (P["lr"] * k) * y)
                        base = float(root(net, rt))
                        if base <= float(v.detach()) + TOL:
                            break
                    orig = [p.detach().clone() for p in ps]
                bud = rec["rho"] * max(0.0, float(v.detach()) - base)
                value = aux(net, at)
                g = torch.autograd.grad(value, ps, allow_unused=True)
                g = [torch.zeros_like(p) if v is None else v for p, v in zip(ps, g)]
                with torch.no_grad():
                    for m in GRID:
                        for p, x, y in zip(ps, orig, g):
                            p.copy_(
                                x
                                - (P["lr"] * float(at[-1].sum() / rt[-1].sum()) * m) * y
                            )
                        rr0 = float(root(net, rt))
                        aa = float(aux(net, at))
                        if (
                            rr0 <= base + bud + TOL
                            and aa <= float(value.detach()) + TOL
                        ):
                            break
                mismatches += k != rec["root_scale"] or m != rec["aux_scale"]
                error = max(error, abs(rr0 - rec["actual_loss"]))
            old = (RUN / "models" / l / str(seed) / (a + ".bin")).read_bytes()
            err = float(
                np.max(
                    np.abs(
                        np.frombuffer(bytes_net(net, n)[20:], dtype="<f4")
                        - np.frombuffer(old[20:], dtype="<f4")
                    )
                )
            )
            assert math.isfinite(err) and math.isfinite(error)
            out[l + ":" + a] = dict(
                steps=P["epochs"],
                scale_disagreements=mismatches,
                max_root_loss_error=error,
                max_param_error=err,
            )
    return dict(steps=len(rows), per_arm=summary, replay=out)


def balanced_trust():
    b = read(D / "BALANCED149.json")
    p = RUN / "BALANCED_TRUST149.jsonl"
    assert sha(p) == b["trust_sha"]
    rows, s = audit_trials(p)
    for seed, rr in b["results"].items():
        for a, z in rr.items():
            x = [r for r in rows if str(r["seed"]) == seed and r["arm"] == a]
            assert (
                len(x) == z["trust_steps"]
                and sum(r["aux_scale"] > 0 for r in x) == z["trust_accepted"]
            )
    p = read(D / "BALANCED_PLAN149.json")
    q = read(
        ROOT
        / "docs/research/quartz_origin146_selective_learning_20261204/BALANCED_PLAN146.json"
    )

    def board(h):
        b = [0] * 9
        for i, m in enumerate(h):
            assert b[m] == 0
            b[m] = 1 if i % 2 == 0 else -1
        return tuple(b)

    assert not (
        {board(x["history"]) for x in p["train"] + p["test"]}
        & {board(x["history"]) for x in q["train"] + q["test"]}
    )
    q2 = read(
        ROOT
        / "docs/research/quartz_origin147_trust_region_learning_20261204/BALANCED_PLAN147.json"
    )
    assert not (
        {board(x["history"]) for x in p["train"] + p["test"]}
        & {board(x["history"]) for x in q2["train"] + q2["test"]}
    )
    q3 = read(
        ROOT
        / "docs/research/quartz_origin148_value_learning_20261204/BALANCED_PLAN148.json"
    )
    assert not (
        {board(x["history"]) for x in p["train"] + p["test"]}
        & {board(x["history"]) for x in q3["train"] + q3["test"]}
    )
    return dict(steps=len(rows), per_arm=s, prior_balanced_board_disjoint=True)
