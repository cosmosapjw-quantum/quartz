"""Additional actual NN learning on independent exact probe acquisition/test pools."""

from train150 import *
from external150 import pyspiel, replay
from probe150 import G
from metrics150 import load
import random


def main():
    cal = read(D / "PROBE_CAL150.json")["rows"]
    test = read(D / "PROBE_TEST150.json")["rows"]
    rc, _ = load("probe_cal")
    rt, _ = load("probe_test")
    raw = {(r["lane"], r["family"]): r for r in rc + rt}
    main = {sp: getrows(sp) for sp in ("train", "calibration", "acceptance", "test")}
    plans = {}
    out = {}
    models = {}
    for l in G:

        def board(h):
            s = replay(G[l], h)
            return str(s), s.current_player()

        seen = set()
        fs = set()

        def exclude(h, x=None):
            seen.add(board(h))
            if x is not None:
                fs.add(tuple(x))

        for sp in main:
            for r in main[sp][l]:
                exclude(r["history"], r["x"])
                for pair in r["teachers143"]["LE"]["expansion145"]["pairs"]:
                    for k in ("exact", "ordinary"):
                        z = pair[k]
                        exclude(r["history"] + z["suffix_ids"], z["x"])
        if l == "tictactoe":
            for cyc, slug in (
                (146, "selective_learning"),
                (147, "trust_region_learning"),
                (148, "value_learning"),
                (149, "decision_learning"),
            ):
                path = (
                    ROOT
                    / "docs/research"
                    / f"quartz_origin{cyc}_{slug}_20261204"
                    / f"BALANCED_PLAN{cyc}.json"
                )
                if path.is_file():
                    z = read(path)
                    for r in z["train"] + z["test"]:
                        exclude(r["history"])
        else:
            path = (
                ROOT
                / "docs/research/quartz_origin149_decision_learning_20261204/LATE_BALANCED_PLAN149.json"
            )
            z = read(path)[l]
            for r in z.get("train", []) + z.get("test", []):
                exclude(r["history"])
        pools = {}
        reject = Counter()
        for sp, rs in (("fit", cal), ("test", test)):
            pp = defaultdict(list)
            for r in rs:
                if r["lane"] != l:
                    continue
                if r["values"] is None:
                    reject[sp + "_no_oracle"] += 1
                    continue
                z = raw[l, r["family"]]
                assert z["history"] == r["history"]
                b = board(z["history"])
                f = tuple(z["x"])
                if b in seen or f in fs:
                    reject[sp + "_overlap"] += 1
                    continue
                seen.add(b)
                fs.add(f)
                pp[max(r["values"])].append((r, z))
            pools[sp] = pp
        classes = [
            k
            for k in (-1, 0, 1)
            if min(len(pools[sp][k]) for sp in ("fit", "test")) >= 4
        ]
        plan = dict(
            lane=l,
            classes=classes,
            pools={
                sp: {str(k): len(v) for k, v in pp.items()} for sp, pp in pools.items()
            },
            excluded=dict(reject),
        )
        if len(classes) < 2:
            plan["status"] = "INSUFFICIENT_CLASSES"
            plans[l] = plan
            out[l] = plan
            print("BALANCE", plan, flush=True)
            continue
        k = min(12, min(len(pools[sp][i]) for sp in ("fit", "test") for i in classes))
        rng = random.Random(15021)
        sel = {}
        for sp, pp in pools.items():
            sel[sp] = []
            for i in classes:
                rng.shuffle(pp[i])
                sel[sp] += pp[i][:k]
        train, test0 = sel["fit"], sel["test"]
        plan.update(
            status="PASS",
            per_class=k,
            fit=[
                dict(family=r["family"], history=r["history"], value=max(r["values"]))
                for r, z in train
            ],
            test=[
                dict(family=r["family"], history=r["history"], value=max(r["values"]))
                for r, z in test0
            ],
        )
        plans[l] = plan
        base, _, _, _, _ = partition(main["train"][l])
        br = records(base, "B")
        n = base[0]["n_actions"]
        w = 0.5 * len(br) / len(train)
        extra = {
            a: [
                (
                    z["x"],
                    z["legal"],
                    z["arms"]["P0"]["empirical"],
                    z["arms"]["P0"]["empirical_value"]
                    if a in ("E", "EA")
                    else max(r["values"]),
                    w,
                )
                for r, z in train
            ]
            for a in ("E", "X", "EA", "XA")
        }
        tr = [
            (z["x"], z["legal"], z["arms"]["P0"]["empirical"], max(r["values"]), 1.0)
            for r, z in test0
        ]
        t = tensor_records(tr, n)
        res = {}
        for seed in P["optimizer_seeds"]:
            torch.manual_seed(seed)
            init = Net(n)
            res[str(seed)] = {}
            for a in ("B", "E", "X", "BA", "EA", "XA"):
                net = copy.deepcopy(init)
                tt = tensor_records(br + extra.get(a, []), n)
                op = (
                    torch.optim.Adam(net.parameters(), lr=P["adam_lr"])
                    if a in ("BA", "EA", "XA")
                    else None
                )
                st0 = time.process_time_ns()
                for i in range(P["epochs"]):
                    net.zero_grad(set_to_none=True)
                    loss, _, _ = loss149(net, tt)
                    (loss * tt[-1].sum() / len(br)).backward()
                    if op:
                        op.step()
                    else:
                        with torch.no_grad():
                            for q in net.parameters():
                                q.add_(q.grad, alpha=-P["lr"])
                cpu = time.process_time_ns() - st0
                path = RUN / f"balanced150_{l}_{seed}_{a}.bin"
                path.write_bytes(bytes_net(net, n))
                models[path.name] = sha(path)
                with torch.no_grad():
                    logits, val = net(t[0])
                    prob = torch.softmax(logits.masked_fill(~t[1], -1e9), 1)
                    cs = {}
                    for i in classes:
                        ii = [
                            j for j, (r, z) in enumerate(test0) if max(r["values"]) == i
                        ]
                        rr = []
                        greedy = []
                        for j in ii:
                            r, z = test0[j]
                            assert len(set(z["legal"])) == len(z["legal"])
                            p0 = [float(prob[j, m]) for m in z["legal"]]
                            rr.append(i - sum(v * q for v, q in zip(r["values"], p0)))
                            greedy.append(
                                i
                                - r["values"][max(range(len(p0)), key=lambda a: p0[a])]
                            )
                        cs[str(i)] = dict(
                            n=len(ii),
                            mse=float(((val[ii] - i) ** 2).mean()),
                            prior_regret=mean(rr),
                            greedy_regret=mean(greedy),
                        )
                res[str(seed)][a] = dict(
                    classes=cs,
                    macro_mse=mean(x["mse"] for x in cs.values()),
                    macro_prior_regret=mean(x["prior_regret"] for x in cs.values()),
                    macro_greedy_regret=mean(x["greedy_regret"] for x in cs.values()),
                    model_sha=sha(path),
                    cpu_ns=cpu,
                )
        out[l] = dict(
            plan=plan,
            result=res,
            base_roots=len(br),
            acquisition_calls={
                sp: sum(z["arms"]["P0"]["evals"] for r, z in rows)
                for sp, rows in sel.items()
            },
        )
        print(
            "BALANCE",
            l,
            classes,
            k,
            {
                s: {a: (z["macro_mse"], z["macro_prior_regret"]) for a, z in v.items()}
                for s, v in res.items()
            },
            flush=True,
        )
    write(D / "BALANCED_PLAN150.json", plans)
    write(
        D / "BALANCED150.json",
        dict(
            lanes=out,
            models=models,
            scope="actual cal probe acquisition and independent test probe, prior exact decision regret not final MCTS; no main selection. Classes not fabricated. P0 calls already counted in probe.",
        ),
    )


if __name__ == "__main__":
    main()
