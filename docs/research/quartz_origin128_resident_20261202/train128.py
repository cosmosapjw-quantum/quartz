"""Paired full actual teacher data; group split before any augmentation.
Bounded scratch training, not a claim of a sufficiently strong evaluator."""

from checkpoint128 import *
import experiment128 as ex, runner128 as r
import collections as C, random, time
import numpy as np
from exit_train import AlphaZeroNet, GAME_CONFIGS, sym_maps
from quartz.memory126 import state_sha
import torch
import torch.nn.functional as tf

SEED = 12831
EPOCHS = 3
BATCH = 256
THREADS = 4
MAPS = np.asarray(sym_maps())
CFG = dict(GAME_CONFIGS["gomoku7"])


def encode(h, history):
    k = ex.exact_key(h, 0 if history else len(h))
    e = ex.planes(k)
    x = np.zeros((17, 49), np.float32)
    for j, m in enumerate(e[:16]):
        for i in range(49):
            x[j, i] = (m >> i) & 1
    x[16] = e[16]
    return x


def load_records():
    sources = sorted((P2 / "results_p2/exit").glob("*selfplay*.jsonl"))
    rows = []
    games = 0
    ct = C.Counter()
    for f in sources:
        for i, l in enumerate(f.open()):
            g = json.loads(l)
            h = [int(x) for x in g["opening_id"].split("_")[1:]]
            group = ex.canonical(h)
            b = r.board(h)
            win = 0
            games += 1
            for j, z in enumerate(g["moves"]):
                pl = 1 if len(h) % 2 == 0 else -1
                mv = z["best"]
                assert b[mv] == 0 and not win
                p = np.zeros(49, np.float32)
                for a, v in z.get("pi", []):
                    assert 0 <= a < 49 and np.isfinite(v) and v >= 0
                    if b[a] == 0:
                        p[a] += v
                    else:
                        ct["masked_policy_entries"] += 1
                if p.sum() > 0:
                    p /= p.sum()
                    y = 2 * (g["x_score"] if z["side"] == "X" else 1 - g["x_score"]) - 1
                    assert y in (-1, 0, 1)
                    rows.append((group, tuple(h), p, y, f.name, i, j))
                else:
                    ct["no_policy"] += 1
                b[mv] = pl
                h.append(mv)
                if ex.b.winner_after(b, mv, pl):
                    win = pl
                    assert j == len(g["moves"]) - 1
            assert win or all(b)
            assert g["x_score"] == (
                0.5 if not win else float((win == 1) == g["x_black"])
            )
    groups = sorted(set(x[0] for x in rows))
    rng = random.Random(SEED)
    rng.shuffle(groups)
    val = set(groups[: len(groups) // 5])
    vs = [x for x in rows if x[0] in val]
    vkeys = set(ex.canonical(x[1]) for x in vs)
    ts = [x for x in rows if x[0] not in val and ex.canonical(x[1]) not in vkeys]
    assert not ({x[0] for x in ts} & {x[0] for x in vs})
    assert not ({ex.canonical(x[1]) for x in ts} & vkeys)
    counts = dict(
        games=games,
        samples=len(rows),
        groups=len(groups),
        train=len(ts),
        val=len(vs),
        train_groups=len(set(x[0] for x in ts)),
        val_groups=len(set(x[0] for x in vs)),
        removed_crossfold=len(rows) - len(ts) - len(vs),
        **dict(ct),
    )
    return ts, vs, counts, sources


def tactical(exclude):
    rng = random.Random(SEED + 1)
    out = {"win": [], "block": []}
    attempts = 0

    def wins(b, p):
        z = []
        for m in np.flatnonzero(b == 0):
            b[m] = p
            if ex.b.winner_after(b, m, p):
                z.append(int(m))
            b[m] = 0
        return z

    while min(map(len, out.values())) < 128 and attempts < 20000:
        attempts += 1
        h = rng.sample(range(49), rng.randrange(5, 18))
        b = np.zeros(49, np.int8)
        ok = True
        for i, m in enumerate(h):
            p = 1 if i % 2 == 0 else -1
            b[m] = p
            if ex.b.winner_after(b, m, p):
                ok = False
                break
        if not ok:
            continue
        key = ex.canonical(h)
        if key in exclude:
            continue
        p = 1 if len(h) % 2 == 0 else -1
        a = wins(b, p)
        c = wins(b, -p)
        kind = "win" if len(a) == 1 else "block" if not a and len(c) == 1 else None
        if kind and len(out[kind]) < 128:
            out[kind].append(dict(h=h, target=(a if kind == "win" else c)[0]))
            exclude.add(key)
    assert all(len(v) == 128 for v in out.values())
    return dict(
        panels=out,
        attempts=attempts,
        scope="generated legal trajectories, unique immediate win or unique necessary block, D4 board disjoint from all training/validation",
    )


def arrays(rows):
    h = np.asarray([encode(x[1], True) for x in rows])
    s = np.asarray([encode(x[1], False) for x in rows])
    p = np.asarray([x[2] for x in rows])
    y = np.asarray([x[3] for x in rows], np.float32)
    return h, s, p, y


def dataset():
    ts, vs, counts, sources = load_records()
    hx, sx, pi, y = arrays(ts)
    hv, sv, pv, yv = arrays(vs)
    bank = tactical({ex.canonical(x[1]) for x in ts + vs})
    np.savez_compressed(
        RUN / "PAIRED_DATA128.npz", H=hx, S=sx, pi=pi, y=y, HV=hv, SV=sv, pv=pv, yv=yv
    )
    # Row lineage makes all paired labels reproducible, not just arrays.
    write(
        RUN / "DATA_LINEAGE128.json",
        dict(
            train=[[x[4], x[5], x[6]] for x in ts], val=[[x[4], x[5], x[6]] for x in vs]
        ),
    )
    write(RUN / "TACTICAL128.json", bank)
    lock = dict(
        counts=counts,
        sources={str(f): sha(f) for f in sources},
        data_sha=sha(RUN / "PAIRED_DATA128.npz"),
        lineage_sha=sha(RUN / "DATA_LINEAGE128.json"),
        tactical_sha=sha(RUN / "TACTICAL128.json"),
        seed=SEED,
        epochs=EPOCHS,
        batch=BATCH,
        threads=THREADS,
        augmentation="one common seeded D4 per example per epoch; group split before augmentation",
        adequacy="prospective scoped test top1>=0.8 on both unique-win/unique-block panels, not Elo",
        scope="same previous teacher labels, two paired scratch weights, no independent teacher or population claim",
    )
    write(D / "TRAINLOCK128.json", lock)
    print("DATA128", json.dumps(lock), flush=True)
    return lock


def val(model, x, p, y):
    model.eval()
    tot = np.zeros(3)
    with torch.inference_mode():
        for i in range(0, len(x), BATCH):
            a = torch.from_numpy(x[i : i + BATCH].reshape(-1, 17, 7, 7))
            b = torch.from_numpy(p[i : i + BATCH])
            c = torch.from_numpy(y[i : i + BATCH])
            logits, v = model(a)
            ce = -(b * tf.log_softmax(logits, dim=1)).sum(1)
            m = (v.view(-1) - c) ** 2
            tot += [float(ce.sum()), float(m.sum()), len(a)]
    return dict(ce=float(tot[0] / tot[2]), mse=float(tot[1] / tot[2]))


def probe(model, bank, history):
    model.eval()
    out = {}
    with torch.inference_mode():
        for kind, qs in bank["panels"].items():
            x = np.stack([encode(q["h"], history) for q in qs])
            logits, _ = model(torch.from_numpy(x.reshape(-1, 17, 7, 7)))
            p = logits.softmax(1).numpy()
            hits = 0
            mass = 0.0
            for q, row in zip(qs, p):
                legal = r.board(q["h"]) == 0
                row = np.where(legal, row, 0.0)
                row = row / row.sum()
                hits += int(row.argmax() == q["target"])
                mass += float(row[q["target"]])
            out[kind] = dict(n=len(qs), top1=hits / len(qs), mass=mass / len(qs))
    return out


def train():
    lock = dataset()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    data = np.load(RUN / "PAIRED_DATA128.npz")
    p = data["pi"]
    y = data["y"]
    pv = data["pv"]
    yv = data["yv"]
    bank = read(RUN / "TACTICAL128.json")
    rng = np.random.default_rng(SEED)
    orders = [
        (rng.permutation(len(p)), rng.integers(0, 8, size=len(p)))
        for _ in range(EPOCHS)
    ]
    results = {}
    initial = None
    for a in ("S", "H"):
        torch.manual_seed(SEED)
        model = AlphaZeroNet(CFG)
        ident = state_sha(model)
        if initial is None:
            initial = ident
        assert ident == initial
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        x = data[a]
        logs = []
        t = time.monotonic()
        for ep, (order, sym) in enumerate(orders):
            model.train()
            tot = np.zeros(3)
            for i in range(0, len(order), BATCH):
                ids = order[i : i + BATCH]
                k = sym[i : i + len(ids)]
                xx = x[ids].copy()
                pp = p[ids].copy()
                for j in range(8):
                    sel = np.flatnonzero(k == j)
                    if len(sel):
                        xx[sel] = xx[sel][:, :, MAPS[j]]
                        pp[sel] = pp[sel][:, MAPS[j]]
                xt = torch.from_numpy(xx.reshape(-1, 17, 7, 7))
                pt = torch.from_numpy(pp)
                yt = torch.from_numpy(y[ids])
                logits, v = model(xt)
                ce = -(pt * tf.log_softmax(logits, dim=1)).sum(1).mean()
                mse = tf.mse_loss(v.view(-1), yt)
                opt.zero_grad()
                (ce + mse).backward()
                opt.step()
                tot += [
                    float(ce.detach()) * len(ids),
                    float(mse.detach()) * len(ids),
                    len(ids),
                ]
            q = dict(
                epoch=ep,
                train_ce=float(tot[0] / tot[2]),
                train_mse=float(tot[1] / tot[2]),
                validation={b: val(model, data[b + "V"], pv, yv) for b in "SH"},
                elapsed_s=time.monotonic() - t,
            )
            logs.append(q)
            print("EPOCH128", a, json.dumps(q), flush=True)
        probes = {b: probe(model, bank, b == "H") for b in "SH"}
        f = RUN / (a + "_history128.pt")
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                cfg={
                    k: CFG[k]
                    for k in ("board", "ch", "actions", "filters", "blocks", "vh")
                },
                provenance=dict(
                    lock=sha(D / "TRAINLOCK128.json"),
                    encoding=a,
                    initial=initial,
                    logs=logs,
                ),
            ),
            f,
        )
        results[a] = dict(
            path=str(f),
            sha256=sha(f),
            state_sha=state_sha(model),
            logs=logs,
            probe=probes,
            adequate=all(v["top1"] >= 0.8 for v in probes[a].values()),
        )
    write(
        D / "TRAIN128.json",
        dict(
            lock_sha=sha(D / "TRAINLOCK128.json"),
            initial_state_sha=initial,
            models=results,
            scope="bounded matched scratch training from actual previous P2 teacher histories; no engine performance or independent teacher generalization claim",
        ),
    )
    print("TRAIN128", json.dumps(read(D / "TRAIN128.json")), flush=True)


def audit():
    lock = read(D / "TRAINLOCK128.json")
    report = read(D / "TRAIN128.json")
    assert sha(D / "TRAINLOCK128.json") == report["lock_sha"]
    for f, h in lock["sources"].items():
        assert sha(f) == h
    for name, k in (
        ("PAIRED_DATA128.npz", "data_sha"),
        ("DATA_LINEAGE128.json", "lineage_sha"),
        ("TACTICAL128.json", "tactical_sha"),
    ):
        assert sha(RUN / name) == lock[k]
    ts, vs, counts, sources = load_records()
    assert counts == lock["counts"]
    data = np.load(RUN / "PAIRED_DATA128.npz")
    for rows, names in ((ts, ("H", "S", "pi", "y")), (vs, ("HV", "SV", "pv", "yv"))):
        for a, x in zip(names, arrays(rows)):
            assert np.array_equal(data[a], x)
    assert tactical({ex.canonical(x[1]) for x in ts + vs}) == read(
        RUN / "TACTICAL128.json"
    )
    torch.set_num_threads(THREADS)
    bank = read(RUN / "TACTICAL128.json")
    for a, v in report["models"].items():
        assert sha(v["path"]) == v["sha256"]
        m = AlphaZeroNet(CFG)
        raw = torch.load(v["path"], map_location="cpu", weights_only=False)
        m.load_state_dict(raw["model_state_dict"])
        assert (
            state_sha(m) == v["state_sha"]
            and raw["provenance"]["initial"] == report["initial_state_sha"]
        )
        for b in "SH":
            got = val(m, data[b + "V"], data["pv"], data["yv"])
            assert all(
                abs(got[k] - v["logs"][-1]["validation"][b][k]) < 1e-6 for k in got
            )
            got = probe(m, bank, b == "H")
            for k, w in got.items():
                assert (
                    w["top1"] == v["probe"][b][k]["top1"]
                    and abs(w["mass"] - v["probe"][b][k]["mass"]) < 1e-6
                )
    return dict(
        data_regenerated=True,
        metrics_rechecked=True,
        model_hashes_verified=True,
        adequate={a: v["adequate"] for a, v in report["models"].items()},
    )


if __name__ == "__main__":
    train()
