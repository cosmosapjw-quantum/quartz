"""Bounded paired teacher-distribution pilot; not a competence or NI test."""

from checkpoint113 import *
import experiment113 as ex
import random, collections as C


def bench(x, y, model, split, out, record=False):
    p = read(D / "PLAN113.json")
    panel = p["panels"][split]
    assert sha(panel["path"]) == panel["sha256"]
    assert not out.exists()
    out.parent.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        P2_RUST_BINARY=str(ex.NEW),
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cmd = [
        str(ex.PY),
        str(ROOT / "scripts/p2/p2bench.py"),
        "--x",
        x,
        "--y",
        y,
        "--models",
        model,
        "--openings-file",
        panel["path"],
        "--workers",
        "2",
        "--block",
        "4",
        "--out",
        str(out),
    ]
    if record:
        cmd.append("--record-policy")
    with out.with_suffix(".log").open("w") as o:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=o, stderr=subprocess.STDOUT)
    assert r.returncode == 0, out.with_suffix(".log").read_text()[-4000:]
    m = read(out.with_suffix(".manifest.json"))
    assert (
        m["binary_sha256"] == sha(ex.NEW)
        and m["openings_file_sha256"] == panel["sha256"]
    )
    rows = [json.loads(l) for l in out.open()]
    ids = {q["opening_id"] for q in read(panel["path"])["openings"]}
    assert len(rows) == 2 * len(ids) and {
        (g["opening_id"], g["x_black"]) for g in rows
    } == {(i, c) for i in ids for c in (True, False)}
    for g in rows:
        b = [0] * 49
        pl = 1
        for k in map(int, g["opening_id"].split("_")[1:]):
            b[k] = pl
            pl = -pl
        win = 0
        for j, z in enumerate(g["moves"]):
            mv = z["best"]
            assert (
                0 <= mv < 49
                and not b[mv]
                and not z.get("illegal")
                and not z.get("server_restart")
            )
            assert z["ec"] == z["rows"] and z["side"] == (
                "X" if (pl == 1) == g["x_black"] else "Y"
            )
            b[mv] = pl
            if record:
                assert z.get("pi") is not None
            if ex.b.winner_after(b, mv, pl):
                win = pl
                assert j == len(g["moves"]) - 1
                break
            pl = -pl
        if not win:
            assert all(b)
        assert g["x_score"] == (0.5 if not win else float((win == 1) == g["x_black"]))
    return rows


def board_key(x):
    import numpy as np

    return ex.b.canonical(np.flatnonzero(x[0]).tolist(), np.flatnonzero(x[1]).tolist())


def probe_bank(exclude):
    from sibling113 import profile, terminal, bits

    rng = random.Random(11377)
    out = {"win": [], "block": []}
    seen = set(exclude)
    attempts = 0
    while min(map(len, out.values())) < 64 and attempts < 20000:
        attempts += 1
        a = b = 0
        pl = 1
        for _ in range(rng.randrange(5, 23)):
            m = rng.choice(list(bits(((1 << 49) - 1) ^ (a | b))))
            if terminal(a | m, b, 7, 4) == 1:
                break
            a, b = b, a | m
            pl = -pl
        key = ex.b.canonical(
            [i.bit_length() - 1 for i in bits(a)], [i.bit_length() - 1 for i in bits(b)]
        )
        if key in seen:
            continue
        _, w, _, _ = profile(a, b, 7, 4)
        kind = "win" if w[0] else "block" if w[1].bit_count() == 1 else None
        if kind is None or len(out[kind]) >= 64:
            continue
        seen.add(key)
        board = [0] * 49
        for i in bits(a):
            board[i.bit_length() - 1] = pl
        for i in bits(b):
            board[i.bit_length() - 1] = -pl
        out[kind].append(
            dict(
                board=board,
                player=pl,
                targets=[
                    i.bit_length() - 1 for i in bits(w[0] if kind == "win" else w[1])
                ],
            )
        )
    assert all(len(x) == 64 for x in out.values())
    write(
        D / "TACTICAL_BANK113.json",
        dict(
            seed=11377,
            excluded=len(exclude),
            attempts=attempts,
            panels=out,
            scope="random reachable exact win/unique-block board diagnostic, no strength threshold",
        ),
    )
    return out


def probe(model, bank, et):
    import numpy as np, torch

    out = {}
    model.eval()
    with torch.inference_mode():
        for kind, rows in bank.items():
            x = torch.from_numpy(
                np.stack(
                    [et.encode_engine_nohistory(r["board"], r["player"]) for r in rows]
                ).reshape(-1, 17, 7, 7)
            )
            logits, _ = model(x)
            scores = []
            mass = []
            for r, l in zip(rows, logits):
                l = l.clone()
                l[torch.tensor([v != 0 for v in r["board"]])] = -torch.inf
                p = torch.softmax(l, dim=0)
                scores.append(int(int(torch.argmax(p)) in r["targets"]))
                mass.append(float(p[r["targets"]].sum()))
            out[kind] = dict(
                n=len(rows),
                top1=sum(scores) / len(rows),
                mean_target_mass=sum(mass) / len(rows),
            )
    return out


def run():
    import numpy as np, torch
    import torch.nn.functional as F
    import exit_train as et
    import p2analyze as pa

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p = read(D / "PLAN113.json")
    t = RUN / "train"
    t.mkdir(exist_ok=True)
    tr = p["training"]
    sources = {}
    ids = [q["opening_id"] for q in read(p["panels"]["train"]["path"])["openings"]]
    rng = random.Random(11331)
    rng.shuffle(ids)
    val = set(ids[: tr["validation_families"]])
    train = set(ids[tr["validation_families"] :])
    data = {}
    exclude = set()
    for policy in ("A1", "C3L"):
        out = t / (policy + "_teacher.jsonl")
        rows = bench(
            policy + "@64", policy + "@64", "X1=" + str(ex.EV), "train", out, True
        )
        assert len(rows) == 160
        for label, group in (("train", train), ("val", val)):
            f = t / (policy + "_" + label + ".jsonl")
            f.write_text(
                "".join(
                    json.dumps(r, separators=(",", ":")) + "\n"
                    for r in rows
                    if r["opening_id"] in group
                )
            )
        data[policy] = [
            et.load_samples([str(t / (policy + "_" + s + ".jsonl"))])
            for s in ("train", "val")
        ]
        trainkeys = {board_key(x) for x in data[policy][0][0]}
        x, pi, z, n = data[policy][1]
        keep = np.array([board_key(i) not in trainkeys for i in x], dtype=bool)
        exclude.update(trainkeys)
        exclude.update(board_key(i) for i in x)
        raw_val = len(x)
        data[policy][1] = (x[keep], pi[keep], z[keep], n)
        sources[policy] = dict(
            path=str(out),
            sha256=sha(out),
            games=len(rows),
            raw_train=len(data[policy][0][0]),
            raw_val=raw_val,
            filtered_val=len(x[keep]),
            moves=sum(len(g["moves"]) for g in rows),
            forward_rows=sum(g["agg"][s]["rows"] for g in rows for s in ("X", "Y")),
        )
    ntrain = min(len(v[0][0]) for v in data.values())
    nval = min(len(v[1][0]) for v in data.values())
    assert ntrain > 0 and nval > 0
    bank = probe_bank(exclude)
    cfg = dict(et.GAME_CONFIGS["gomoku7"])
    maps = et.sym_maps()
    models = {}
    for seed in tr["seeds"]:
        for policy in ("A1", "C3L"):
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            gen = np.random.default_rng(seed)
            (x, pi, z, _), (xv, pv, zv, _) = data[policy]
            a = gen.permutation(len(x))[:ntrain]
            v = gen.permutation(len(xv))[:nval]
            x, pi, z = x[a], pi[a], z[a]
            xv, pv, zv = xv[v], pv[v], zv[v]
            xa = np.concatenate([x[:, :, m] for m in maps])
            pa_ = np.concatenate([pi[:, m] for m in maps])
            za = np.concatenate([z for _ in maps])
            q = gen.permutation(len(xa))
            xt = torch.from_numpy(xa[q].reshape(-1, 17, 7, 7))
            pt = torch.from_numpy(pa_[q])
            zt = torch.from_numpy(za[q])
            xv = torch.from_numpy(xv.reshape(-1, 17, 7, 7))
            pv = torch.from_numpy(pv)
            zv = torch.from_numpy(zv)
            model = et.AlphaZeroNet(cfg)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            logs = []
            for ep in range(tr["epochs"]):
                model.train()
                tot = [0.0, 0.0, 0]
                for i in range(0, len(xt), tr["batch"]):
                    xb, pb, zb = (
                        xt[i : i + tr["batch"]],
                        pt[i : i + tr["batch"]],
                        zt[i : i + tr["batch"]],
                    )
                    logits, vs = model(xb)
                    lp = -(pb * F.log_softmax(logits, dim=1)).sum(1).mean()
                    lv = F.mse_loss(vs.view(-1), zb)
                    opt.zero_grad()
                    (lp + lv).backward()
                    opt.step()
                    tot[0] += float(lp.detach()) * len(xb)
                    tot[1] += float(lv.detach()) * len(xb)
                    tot[2] += len(xb)
                model.eval()
                with torch.inference_mode():
                    logits, vs = model(xv)
                    vlp = float(-(pv * F.log_softmax(logits, dim=1)).sum(1).mean())
                    vlv = float(F.mse_loss(vs.view(-1), zv))
                row = dict(
                    epoch=ep,
                    train_ce=tot[0] / tot[2],
                    train_mse=tot[1] / tot[2],
                    val_ce=vlp,
                    val_mse=vlv,
                )
                logs.append(row)
                print("TRAIN113", policy, seed, row, flush=True)
            name = policy + "_" + str(seed)
            path = t / (name + "_scratch113.pt")
            torch.save(
                dict(
                    model_state_dict=model.state_dict(),
                    cfg={
                        k: cfg[k]
                        for k in ("board", "ch", "actions", "filters", "blocks", "vh")
                    },
                    provenance=dict(
                        seed=seed,
                        teacher="EXIT1",
                        source=sources[policy],
                        training_openings=sorted(train),
                        validation_openings=sorted(val),
                        encoding="engine_nohistory_all8",
                        train_samples=ntrain,
                        val_samples=nval,
                        epochs=tr["epochs"],
                        log=logs,
                    ),
                ),
                path,
            )
            models[name] = dict(
                policy=policy,
                seed=seed,
                path=str(path),
                sha256=sha(path),
                logs=logs,
                probe=probe(model, bank, et),
            )
    assert len({m["sha256"] for m in models.values()}) == 4
    write(
        D / "TRAINLOCK113.json",
        dict(
            sources=sources,
            models=models,
            train_openings=sorted(train),
            val_openings=sorted(val),
            matched_train=ntrain,
            matched_val=nval,
            epochs=tr["epochs"],
            tactical_sha=sha(D / "TACTICAL_BANK113.json"),
            scope="four new scratch evaluators, paired initializations across teacher policy and two independent seeds, small exploratory; no held-out confirmation",
        ),
    )
    # Local raw lock preserved before transfer. Fixed protocol, no selection.
    out = {}
    for name, m in models.items():
        for x, y in (("T5@64", "A1@64"), ("A1@32", "A1@64")):
            f = (
                RUN
                / "transfer"
                / (
                    name
                    + "_"
                    + x.replace("@", "_")
                    + "__"
                    + y.replace("@", "_")
                    + ".jsonl"
                )
            )
            rs = bench(x, y, name + "=" + m["path"], "transfer", f)
            a = pa.summarize(rs)
            a.pop("noninferior_vs_y", None)
            a["scope"] = "exploratory, no NI inference"
            a["sha256"] = sha(f)
            a["manifest_sha"] = sha(f.with_suffix(".manifest.json"))
            out[name + ":" + x + "__" + y] = a
            print("TRANSFER113", name, x, y, a["score_x"], a["ratio_ec"], flush=True)
    write(
        D / "TRAIN_PILOT113.json",
        dict(results=out, training=read(D / "TRAINLOCK113.json")),
    )


if __name__ == "__main__":
    run()
