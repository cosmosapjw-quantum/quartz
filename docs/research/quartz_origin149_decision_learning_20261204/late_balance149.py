"""Bounded actual exact small-domain balanced diagnostic.
Fresh probe families, no selection or credit for main learners."""

from train149 import *
from external149 import pyspiel, replay, minimax
from search_audit149 import independent_features
import random

G = {
    "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
    "gravity_connect4": pyspiel.load_game("connect_four"),
}


def rows_for(l, sp):
    return [json.loads(x) for x in (RUN / f"{sp}_{l}.jsonl").open()]


def main():
    p = read(D / "PROBE149.json")
    out = {}
    models = {}
    allplans = {}
    for l in G:
        raw = next(z for z in p["results"] if z["lane"] == l)
        assert sha(RUN / raw["raw"]) == raw["raw_sha"]
        rr = [json.loads(x) for x in (RUN / raw["raw"]).open()]
        assert len(rr) == 96
        lookup = {z["family"]: z for z in raw["rows"]}
        seen = set()
        features = set()

        def key(h):
            s = replay(G[l], h)
            return str(s), s.current_player()

        rootrows = rows_for(l, "train")
        base, inner, _, _, _ = partition(rootrows)
        # Primary panels, including actual selected internal positions.
        for sp in ("train", "calibration", "acceptance", "test"):
            rs = rootrows if sp == "train" else rows_for(l, sp)
            for r in rs:
                seen.add(key(r["history"]))
                features.add(tuple(r["x"]))
                for pair in r["teachers143"]["DV"]["expansion145"]["pairs"]:
                    for z in (pair["exact"], pair["ordinary"]):
                        seen.add(key(r["history"] + z["suffix_ids"]))
                        features.add(tuple(z["x"]))
        prior = (
            ROOT.parent
            / "quartz_origin148_value_learning_run_20261204"
            / f"probe_{l}.jsonl"
        )
        if prior.exists():
            for r in map(json.loads, prior.open()):
                seen.add(key(r["history"]))
        pools = defaultdict(list)
        excluded = Counter()
        for r in rr:
            q = lookup[r["family"]]
            v = q["values"]
            if v is None:
                excluded["no_exact"] += 1
                continue
            assert r["x"] == independent_features(l, r["history"])
            f = tuple(r["x"])
            b = key(r["history"])
            if b in seen or f in features:
                excluded["overlap"] += 1
                continue
            seen.add(b)
            features.add(f)
            pools[int(max(v.values()))].append(r)
        rng = random.Random(14921)
        for pool in pools.values():
            rng.shuffle(pool)
        # Explicitly do not fabricate unavailable draw states. Require at least four
        # per class for a two-by-two split; max twelve per class per split.
        classes = sorted(k for k, z in pools.items() if len(z) >= 4)
        status = "PASS" if len(classes) >= 2 else "INSUFFICIENT_CLASSES"
        plan = dict(
            lane=l,
            status=status,
            pools={str(k): len(v) for k, v in sorted(pools.items())},
            excluded=dict(excluded),
            classes=classes,
        )
        if status != "PASS":
            allplans[l] = plan
            out[l] = plan
            print("LATE_BALANCED", plan, flush=True)
            continue
        k = min(12, min(len(pools[j]) // 2 for j in classes))
        train = [r for j in classes for r in pools[j][:k]]
        test = [r for j in classes for r in pools[j][k : 2 * k]]
        assert len({key(r["history"]) for r in train + test}) == len(train) + len(test)
        plan.update(
            per_class=k,
            train=[
                dict(
                    family=r["family"],
                    history=r["history"],
                    label=lookup[r["family"]]["state_value"],
                )
                for r in train
            ],
            test=[
                dict(
                    family=r["family"],
                    history=r["history"],
                    label=lookup[r["family"]]["state_value"],
                )
                for r in test
            ],
        )
        allplans[l] = plan
        base_rec = records(base, "B")
        n = base[0]["n_actions"]
        w = 0.5 * len(base_rec) / len(train)
        extra = {
            a: [
                (
                    r["x"],
                    r["legal"],
                    r["PB"]["empirical"],
                    r["PB"]["empirical_value"]
                    if a in ("E", "EA")
                    else lookup[r["family"]]["state_value"],
                    w,
                )
                for r in train
            ]
            for a in ("E", "X", "EA", "XA")
        }
        testrec = [
            (
                r["x"],
                r["legal"],
                r["PB"]["empirical"],
                lookup[r["family"]]["state_value"],
                1.0,
            )
            for r in test
        ]
        tt = tensor_records(testrec, n)
        result = {}
        for seed in P["optimizer_seeds"]:
            torch.manual_seed(seed)
            init = Net(n)
            result[str(seed)] = {}
            for a in ("B", "E", "X", "BA", "EA", "XA"):
                net = copy.deepcopy(init)
                t = tensor_records(base_rec + extra.get(a, []), n)
                op = (
                    torch.optim.Adam(net.parameters(), lr=P["adam_lr"])
                    if a in ("BA", "EA", "XA")
                    else None
                )
                start = time.process_time_ns()
                for i in range(P["epochs"]):
                    net.zero_grad(set_to_none=True)
                    loss, _, _ = loss149(net, t)
                    (loss * t[-1].sum() / len(base_rec)).backward()
                    if op is not None:
                        op.step()
                    else:
                        with torch.no_grad():
                            for q in net.parameters():
                                q.add_(q.grad, alpha=-P["lr"])
                cpu = time.process_time_ns() - start
                path = RUN / f"late_model_{l}_{seed}_{a}.bin"
                path.write_bytes(bytes_net(net, n))
                models[path.name] = sha(path)
                with torch.no_grad():
                    logits, pred = net(tt[0])
                    prob = torch.softmax(logits.masked_fill(~tt[1], -1e9), 1)
                    cs = {}
                    for j in classes:
                        ids = [
                            i
                            for i, r in enumerate(test)
                            if lookup[r["family"]]["state_value"] == j
                        ]
                        rr0 = []
                        greedy = []
                        for i in ids:
                            r = test[i]
                            values = lookup[r["family"]]["values"]
                            assert len(set(r["legal"])) == len(r["legal"])
                            rr0.append(
                                j
                                - sum(
                                    float(prob[i, m]) * values[str(m)]
                                    for m in r["legal"]
                                )
                            )
                            greedy.append(
                                j
                                - values[
                                    str(
                                        max(r["legal"], key=lambda m: float(prob[i, m]))
                                    )
                                ]
                            )
                        cs[str(j)] = dict(
                            n=len(ids),
                            mse=float(((pred[ids] - j) ** 2).mean()),
                            prior_expected_regret=mean(rr0),
                            prior_greedy_regret=mean(greedy),
                        )
                result[str(seed)][a] = dict(
                    classes=cs,
                    macro_mse=mean(x["mse"] for x in cs.values()),
                    macro_prior_regret=mean(
                        x["prior_expected_regret"] for x in cs.values()
                    ),
                    macro_greedy_regret=mean(
                        x["prior_greedy_regret"] for x in cs.values()
                    ),
                    cpu_ns=cpu,
                    model_sha=sha(path),
                    steps=P["epochs"],
                )
        out[l] = dict(
            plan,
            result=result,
            base_roots=len(base),
            acquisition_evals=dict(
                train=sum(r["PB"]["evals"] for r in train),
                test=sum(r["PB"]["evals"] for r in test),
            ),
            scope="actual probe PB labels and exact external WDL; learned prior decision regret, not actual MCTS or main selection",
        )
        print(
            "LATE_BALANCED",
            l,
            plan["pools"],
            classes,
            k,
            {
                s: {a: (z["macro_mse"], z["macro_prior_regret"]) for a, z in v.items()}
                for s, v in result.items()
            },
            flush=True,
        )
    write(D / "LATE_BALANCED_PLAN149.json", allplans)
    write(
        D / "LATE_BALANCED149.json",
        dict(
            lanes=out,
            models=models,
            scope="conditional exact classes; actual PB teacher receipts already charged in probe, no fake labels, no main selection. Actual trained prior only; native main arena separate.",
        ),
    )


if __name__ == "__main__":
    main()
