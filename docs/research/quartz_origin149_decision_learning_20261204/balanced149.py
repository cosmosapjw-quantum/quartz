from train149 import *
from external149 import pyspiel, replay, minimax
import random

# Independent exhaustive state-class stratification. Canonical *board* split,
# plus feature exclusion, not history-only exclusion.
G = pyspiel.load_game("tic_tac_toe")


def board(h):
    b = [0] * 9
    for i, a in enumerate(h):
        assert b[a] == 0
        b[a] = 1 if i % 2 == 0 else -1
    return tuple(b)


def feature(h):
    b = list(board(h))
    cp = 1 if len(h) % 2 == 0 else -1
    x = [0.0] * 153
    for t in range(min(7, len(h)) + 1):
        if t:
            b[h[-t]] = 0
        for i, v in enumerate(b):
            if v == cp:
                x[18 * t + i] = 1.0
            elif v == -cp:
                x[18 * t + 9 + i] = 1.0
    if cp == 1:
        x[-9:] = [1.0] * 9
    y = [0.0] * 256
    mask = (1 << 64) - 1
    for i, v in enumerate(x):
        if not v:
            continue
        k = (i + 0x9E3779B97F4A7C15) & mask
        k = ((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9) & mask
        k = ((k ^ (k >> 27)) * 0x94D049BB133111EB) & mask
        k ^= k >> 31
        y[k % 256] += v if k >> 63 == 0 else -v
    return y


def main():
    # Main test already sealed. New balanced diagnostic is independent of all
    # primary panels and does not feed primary selection or main arena models.
    rows = []
    main_train = []
    for split in ("train", "calibration", "acceptance", "test"):
        rs, _ = load(split)
        rs = [r for r in rs if r["lane"] == "tictactoe"]
        rows += rs
        if split == "train":
            main_train = partition(rs)[0]
    seen_f, seen_h = allkeys(rows)
    seen_board = {board(r["history"]) for r in rows}
    for r in rows:
        for p in r["teachers143"]["DV"]["expansion145"]["pairs"]:
            for k in ("exact", "ordinary"):
                seen_board.add(board(r["history"] + p[k]["suffix_ids"]))
    prior = read(
        ROOT
        / "docs/research/quartz_origin146_selective_learning_20261204/BALANCED_PLAN146.json"
    )
    for z in prior["train"] + prior["test"]:
        seen_board.add(board(z["history"]))
        seen_f.add(tuple(feature(z["history"])))
    prior2 = read(
        ROOT
        / "docs/research/quartz_origin147_trust_region_learning_20261204/BALANCED_PLAN147.json"
    )
    for z in prior2["train"] + prior2["test"]:
        seen_board.add(board(z["history"]))
        seen_f.add(tuple(feature(z["history"])))
    prior3 = read(
        ROOT
        / "docs/research/quartz_origin148_value_learning_20261204/BALANCED_PLAN148.json"
    )
    for z in prior3["train"] + prior3["test"]:
        seen_board.add(board(z["history"]))
        seen_f.add(tuple(feature(z["history"])))
    cases = {}
    visited = set()

    def walk(s, h):
        b = board(h)
        if b in visited:
            return
        visited.add(b)
        if s.is_terminal():
            return
        if len(h) >= 3 and b not in seen_board and tuple(feature(h)) not in seen_f:
            v = minimax(s)
            cases[b] = dict(
                history=h, legal=list(s.legal_actions()), values=v, label=max(v)
            )
        for a in s.legal_actions():
            walk(s.child(a), h + [a])

    walk(G.new_initial_state(), [])
    rng = random.Random(14991)
    pools = {str(k): [v for v in cases.values() if v["label"] == k] for k in (-1, 0, 1)}
    for a in pools.values():
        rng.shuffle(a)
        assert len(a) >= 48
    train = []
    test = []
    used_f = set(seen_f)
    for k, a in pools.items():
        out = []
        for z in a:
            f = tuple(feature(z["history"]))
            if f not in used_f:
                out.append(z)
                used_f.add(f)
            if len(out) == 48:
                break
        assert len(out) == 48
        train += out[:24]
        test += out[24:]
    assert len({board(z["history"]) for z in train + test}) == 144
    rng.shuffle(train)
    rng.shuffle(test)
    sel = dict(
        train=train,
        test=test,
        source="OpenSpiel full minimax over unique reachable TTT boards; actual selected histories; board+feature exclusion from primary root and selected interior panels",
        counts={k: len(a) for k, a in pools.items()},
    )
    write(D / "BALANCED_PLAN149.json", sel)
    out = {}
    for sp, zz in (("train", train), ("test", test)):
        inp = RUN / f"balanced_{sp}_input.json"
        write(inp, [z["history"] for z in zz])
        raw = RUN / f"balanced_{sp}.jsonl"
        stderr = RUN / f"balanced_{sp}.stderr.log"
        with raw.open("w") as f, stderr.open("w") as e:
            proc = subprocess.run(
                [
                    str(RUN / "mcts_demo149"),
                    "--hetero149",
                    "tictactoe",
                    "balanced",
                    str(inp),
                ],
                stdout=f,
                stderr=e,
                cwd=ROOT,
                timeout=90,
            )
        rr = [json.loads(l) for l in raw.open()]
        assert proc.returncode == 0 and len(rr) == 72
        for r, z in zip(rr, zz):
            assert (
                r["history"] == z["history"]
                and r["legal"] == z["legal"]
                and r["x"] == feature(r["history"])
            )
            check(r["receipt"])
            assert all(
                lo <= v <= hi
                for (lo, hi), v in zip(r["receipt"]["bounds"], z["values"])
            )
            if r["receipt"]["certificate"]:
                assert z["values"][r["receipt"]["best_index"]] == z["label"]
            r["label"] = z["label"]
            r["exact_values"] = z["values"]
        out[sp] = rr
    base = records(main_train, "B")
    rt = tensor_records(base, 9)
    # The same 72 actually evaluated states; exact vs raw only.
    w = 0.5 * len(base) / 72
    rows0 = {
        a: [
            (
                r["x"],
                r["legal"],
                r["receipt"]["empirical"],
                r["receipt"]["empirical_value"] if a in ("E", "EA") else r["label"],
                w,
            )
            for r in out["train"]
        ]
        for a in ("E", "X", "T", "R", "EA", "XA")
    }
    testrows = [
        (r["x"], r["legal"], r["receipt"]["empirical"], r["label"], 1.0)
        for r in out["test"]
    ]
    tt = tensor_records(testrows, 9)
    res = {}
    models = {}
    for seed in P["optimizer_seeds"]:
        torch.manual_seed(seed)
        init = Net(9)
        res[str(seed)] = {}
        for a in ("B", "E", "X", "D", "T", "R", "BA", "EA", "XA"):
            net = copy.deepcopy(init)
            logs = []
            at = tensor_records(rows0[a], 9) if a in rows0 else None
            t = tensor_records(base + rows0.get(a, []), 9)
            st0 = time.process_time_ns()
            op = (
                torch.optim.Adam(net.parameters(), lr=P["adam_lr"])
                if a in ("BA", "EA", "XA")
                else None
            )
            trials = []
            for i in range(P["epochs"]):
                if a in ("D", "T", "R"):
                    trials.append(
                        step147(
                            net,
                            rt,
                            at if a != "D" else None,
                            P["lr"],
                            0.25 if a == "R" else 0.0,
                        )
                    )
                elif a in ("U", "G"):
                    logs.append(step(net, rt, at, P["lr"], a == "G"))
                else:
                    net.zero_grad(set_to_none=True)
                    l, _, _ = loss149(net, t)
                    (l * t[-1].sum() / len(base)).backward()
                    if op is not None:
                        op.step()
                    else:
                        with torch.no_grad():
                            for p in net.parameters():
                                p.add_(p.grad, alpha=-P["lr"])
            cpu = time.process_time_ns() - st0
            path = RUN / f"balanced_model_{seed}_{a}.bin"
            path.write_bytes(bytes_net(net, 9))
            models[path.name] = sha(path)
            with torch.no_grad():
                logits, pred = net(tt[0])
                prob = torch.softmax(logits.masked_fill(~tt[1], -1e9), 1)
                cs = {}
                for k in (-1, 0, 1):
                    ids = [i for i, r in enumerate(out["test"]) if r["label"] == k]
                    assert len(ids) == 24
                    cs[str(k)] = dict(
                        n=len(ids),
                        mse=float(((pred[ids] - tt[3][ids]) ** 2).mean()),
                        mae=float((pred[ids] - tt[3][ids]).abs().mean()),
                        mean_prediction=float(pred[ids].mean()),
                        optimal_mass=mean(
                            sum(
                                float(prob[i, j])
                                for j, v in zip(
                                    out["test"][i]["legal"],
                                    out["test"][i]["exact_values"],
                                )
                                if v == k
                            )
                            for i in ids
                        ),
                    )
            res[str(seed)][a] = dict(
                classes=cs,
                macro_mse=mean(z["mse"] for z in cs.values()),
                cpu=cpu,
                steps=P["epochs"],
                guard_rejected=sum(z["rejected"] for z in logs),
                conflicts=sum(z["conflict"] for z in logs),
                model_sha=sha(path),
                trust_steps=len(trials),
                trust_accepted=sum(z["aux_scale"] > 0 for z in trials),
            )
            if trials:
                with (RUN / "BALANCED_TRUST149.jsonl").open("a") as f:
                    for i, z in enumerate(trials):
                        f.write(
                            json.dumps(
                                dict(seed=seed, arm=a, step=i, **z),
                                sort_keys=True,
                                allow_nan=False,
                            )
                            + "\n"
                        )
            if logs:
                with (RUN / "BALANCED_GRADIENT149.jsonl").open("a") as f:
                    for i, z in enumerate(logs):
                        f.write(
                            json.dumps(
                                dict(seed=seed, arm=a, step=i, **z),
                                sort_keys=True,
                                allow_nan=False,
                            )
                            + "\n"
                        )
    write(
        D / "BALANCED149.json",
        dict(
            results=res,
            models=models,
            scope=sel["source"]
            + "; separate conditional diagnostic, no main selection; actual native paid B64 teacher; two matched seeds, separate SGD and Adam; prior balanced boards excluded",
            raw={s: sha(RUN / f"balanced_{s}.jsonl") for s in ("train", "test")},
            teacher_evals={
                sp: sum(r["receipt"]["evals"] for r in rr) for sp, rr in out.items()
            },
            base_roots=len(base),
            trust_sha=sha(RUN / "BALANCED_TRUST149.jsonl"),
        ),
    )
    print(
        "BALANCED",
        sel["counts"],
        {s: {a: z["macro_mse"] for a, z in v.items()} for s, v in res.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
