"""Bounded paired teacher-distribution pilot; not a competence or NI test."""

from checkpoint112 import *
import experiment112 as ex
import random, collections as C


def bench(x, y, model, split, out, record=False):
    p = read(D / "PLAN112.json")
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


def run():
    import numpy as np, torch
    import torch.nn.functional as F
    import exit_train as et
    import p2analyze as pa

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p = read(D / "PLAN112.json")
    t = RUN / "train"
    t.mkdir(exist_ok=True)
    sources = {}
    ids = [q["opening_id"] for q in read(p["panels"]["train"]["path"])["openings"]]
    rng = random.Random(11231)
    rng.shuffle(ids)
    val = set(ids[:6])
    train = set(ids[6:])
    data = {}
    for policy in ("A1", "C3L"):
        out = t / (policy + "_teacher.jsonl")
        rows = bench(
            policy + "@64", policy + "@64", "X1=" + str(ex.EV), "train", out, True
        )
        assert len(rows) == 48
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
        sources[policy] = dict(
            path=str(out),
            sha256=sha(out),
            games=len(rows),
            raw_train=len(data[policy][0][0]),
            raw_val=len(data[policy][1][0]),
            moves=sum(len(g["moves"]) for g in rows),
            forward_rows=sum(g["agg"][s]["rows"] for g in rows for s in ("X", "Y")),
        )
    # Match the number of samples/optimizer updates before fitting; keep validation whole-family split.
    ntrain = min(len(v[0][0]) for v in data.values())
    nval = min(len(v[1][0]) for v in data.values())
    assert ntrain > 0 and nval > 0
    cfg = dict(et.GAME_CONFIGS["gomoku7"])
    maps = et.sym_maps()
    models = {}
    for policy in ("A1", "C3L"):
        torch.manual_seed(11231)
        random.seed(11231)
        np.random.seed(11231)
        gen = np.random.default_rng(11231)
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
        for ep in range(2):
            model.train()
            tot = [0.0, 0.0, 0]
            for i in range(0, len(xt), 128):
                xb, pb, zb = xt[i : i + 128], pt[i : i + 128], zt[i : i + 128]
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
            print("TRAIN112", policy, row, flush=True)
        path = t / (policy + "_scratch112.pt")
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                cfg={
                    k: cfg[k]
                    for k in ("board", "ch", "actions", "filters", "blocks", "vh")
                },
                provenance=dict(
                    seed=11231,
                    teacher="EXIT1",
                    source=sources[policy],
                    training_openings=sorted(train),
                    validation_openings=sorted(val),
                    encoding="engine_nohistory_all8",
                    train_samples=ntrain,
                    val_samples=nval,
                    epochs=2,
                    log=logs,
                ),
            ),
            path,
        )
        models[policy] = dict(path=str(path), sha256=sha(path), logs=logs)
    assert models["A1"]["sha256"] != models["C3L"]["sha256"]
    # Freeze actual model identities before the transfer games. No model selection.
    write(
        D / "TRAINLOCK112.json",
        dict(
            sources=sources,
            models=models,
            train_openings=sorted(train),
            val_openings=sorted(val),
            matched_train=ntrain,
            matched_val=nval,
            epochs=2,
            scope="new scratch evaluators, same init seed and matched sample budget; different teacher search distributions; not multiple independent seeds",
        ),
    )
    out = {}
    for policy, m in models.items():
        for x, y in (("R5@64", "A1@64"), ("A1@32", "A1@64")):
            f = (
                RUN
                / "transfer"
                / (
                    policy
                    + "_"
                    + x.replace("@", "_")
                    + "__"
                    + y.replace("@", "_")
                    + ".jsonl"
                )
            )
            rs = bench(x, y, policy + "112=" + m["path"], "transfer", f)
            a = pa.summarize(rs)
            a.pop("noninferior_vs_y", None)
            a["scope"] = "tiny exploratory pilot; no NI inference"
            a["sha256"] = sha(f)
            a["manifest_sha"] = sha(f.with_suffix(".manifest.json"))
            out[policy + ":" + x + "__" + y] = a
    write(
        D / "TRAIN_PILOT112.json",
        dict(results=out, training=read(D / "TRAINLOCK112.json")),
    )
    print(
        "TRAIN_PILOT",
        json.dumps(
            {
                k: {j: v[j] for j in ("games", "score_x", "ratio_ec", "ratio_wall_ms")}
                for k, v in out.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
