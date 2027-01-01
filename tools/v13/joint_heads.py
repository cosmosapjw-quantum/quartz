"""Paired actual training on corrected visit distributions and projected outcomes."""

from pathlib import Path
import gzip
import json
import subprocess
from statistics import mean
from . import paid_train as t, online_verify as verify, fusion_reader as f
from .dev_replay import A, BIN, BINARY, DEV, OUT, digest, fingerprint, require
from .paid_train import aggregate, exact, score, train_reader, SEEDS

ROOT = OUT / "joint01/heads"
PROTOCOL = "d1be53ab62e2f281b96f3aa733ad7ba582fe4d17b31a743f0d9b846f0befca7e"
GATE = OUT / "mid01/cost/proof1/future_cost_gate"
GATE_SHA = "08a5a8b3b48264764faf5d11a3ae2a244a2661878b9e10644cd9d91928aa5102"
MODES = ("OO", "CO", "OC", "CC")


def project(z, bounds):
    require(
        z in (-1, 0, 1)
        and bounds
        and len({x[0] for x in bounds}) == len(bounds)
        and all(
            -1 <= lo <= hi <= 1 and type(lo) is int and type(hi) is int
            for _, lo, hi in bounds
        ),
        "projection",
    )
    return min(max(z, max(x[1] for x in bounds)), max(x[2] for x in bounds))


def effect(x):
    require(set(x) == set(MODES), "missing cell")
    o, p, v, b = [x[m] for m in MODES]
    return dict(
        policy=(p - o + b - v) / 2,
        value=(v - o + b - p) / 2,
        interaction=b - p - v + o,
        joint=b - o,
    )


def labels(train):
    require(digest(GATE) == GATE_SHA, "gate")
    keys = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
    out = {}
    with subprocess.Popen(
        [str(GATE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as gate:
        try:
            for k in keys:
                with gzip.open(f.PANEL / (k + ".jsonl.gz"), "rt") as src:
                    games = {
                        p["gid"]: g
                        for p in map(json.loads, src)
                        if p["role"] == "train"
                        for g in p["games"]
                        if g["arm"] == A
                    }
                rows = []
                for i, r in enumerate(train[k]):
                    g = games[r["game_id"]]
                    require(
                        r in g["rows"] and r["z"] == g["outcome"] * r["player"],
                        "train row",
                    )
                    moves = g["moves"][: r["ply"]]
                    print(k, *moves, file=gate.stdin, flush=True)
                    player, nodes, _, bounds = json.loads(gate.stdout.readline())
                    require(
                        r["player"] == player and r["legal"] == [x[0] for x in bounds],
                        "rule drift",
                    )
                    target = project(r["z"], bounds)
                    rows.append(
                        dict(
                            i=i,
                            moves=moves,
                            player=player,
                            nodes=nodes,
                            bounds=bounds,
                            z=r["z"],
                            target=target,
                        )
                    )
                out[k] = rows
        finally:
            gate.stdin.close()
    require(gate.returncode == 0, "gate status")
    return out


def contrast(fits):
    require(
        len(fits) == 12 and len({(x["seed"], x["treatment"]) for x in fits}) == 12,
        "coverage",
    )
    stats = {}
    for s in SEEDS:
        items = [x for x in fits if x["seed"] == s]
        require(
            len({(x["order"], x["initial"]) for x in items}) == 1
            and all(x["steps"] == 255 and x["verified_reload"] for x in items),
            "matched steps",
        )
        stats[str(s)] = {
            k: effect({x["treatment"]: x["exact"]["macro"][k] for x in items})
            for k in ("regret", "soft", "mse")
        }
    avg = {
        k: {
            m: mean(x[k][m] for x in stats.values())
            for m in ("policy", "value", "interaction", "joint")
        }
        for k in ("regret", "soft", "mse")
    }
    return dict(per_seed=stats, average=avg)


def run(dst):
    import torch
    from . import dev_learning as learn

    plan = dst.parent / "protocol.txt"
    panel = verify.PANEL
    require(
        digest(plan) == PROTOCOL
        and digest(panel) == verify.PIN
        and digest(BIN) == BINARY
        and torch.cuda.is_available(),
        "inputs",
    )
    dst.mkdir()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, test, tr, ev = f.panel()
    train[f.LANE].extend(r for r, c in tr)
    require(
        sum(map(len, train.values())) == 3025
        and sum(map(len, test.values())) == 3542
        and len(tr) == 9
        and len(ev) == 6
        and (learn.LR, learn.EPOCHS, learn.BATCH_SZ) == (0.001, 5, 64),
        "design",
    )
    value_rows = labels(train)
    changed = {
        k: sum(x["z"] != x["target"] for x in rr) for k, rr in value_rows.items()
    }
    print("value changes", changed, flush=True)
    (dst / "labels.json").write_text(json.dumps(value_rows))
    require(sum(changed.values()) > 0, "value factor has no support")
    source = {k: learn.build_batch(rows) for k, rows in train.items()}
    actual = {k: source[k]["z"].clone() for k in value_rows}
    correction = {
        k: torch.as_tensor(
            [v["target"] for v in rr], device="cuda", dtype=actual[k].dtype
        )
        for k, rr in value_rows.items()
    }
    for k, rr in value_rows.items():
        require(
            actual[k].tolist() == [r["z"] for r in rr] and bool(source[k]["end"].all()),
            "value sign or mask",
        )
    ordinary = {k: learn.evaluation_batch(rows) for k, rows in test.items()}
    hard = learn.build_batch([dict(r, visit_probs=c["target"]) for r, c in ev])
    batches, ys, checked = exact(learn, train, panel, dst)
    baseline = source[f.LANE]["pi"].clone()
    gold = learn.build_batch(
        [dict(r, visit_probs=f.policy("proof", r, c)) for r, c in tr]
    )["pi"]
    target = torch.zeros_like(baseline[-9:])
    target[:, : gold.shape[1]] = gold
    require(
        float((baseline[-9:] * target).sum()) == 0 and float(target.sum()) == 9, "proof"
    )
    result = dict(
        **DEV,
        post_hoc=True,
        trainer=digest(Path(t.__file__)),
        gate=GATE_SHA,
        projected=changed,
        labels=digest(dst / "labels.json"),
        plan=PROTOCOL,
        source=digest(Path(__file__)),
        cert=f.CERT,
        panel=verify.PIN,
        training=fingerprint(train),
        test=fingerprint(test),
        training_panel=digest(f.PANEL / "panel.json"),
        binary=BINARY,
        rows=3025,
        ordinary=3542,
        heldout=checked,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        seeds=SEEDS,
        fits=[],
    )
    print("ready", checked, flush=True)
    for i, seed in enumerate(SEEDS):
        for m in MODES[i:] + MODES[:i]:
            source[f.LANE]["pi"].copy_(baseline)
            if m[0] == "C":
                source[f.LANE]["pi"][-9:] = target
            for k in actual:
                source[k]["z"].copy_(correction[k] if m[1] == "C" else actual[k])
            training_loss = fingerprint(
                {k: [g["z"].tolist(), g["pi"].tolist()] for k, g in source.items()}
            )
            path = dst / f"{seed}-{m}.pt"
            trained, cfg, rec = train_reader(learn, source, seed, path)
            first = learn.predictive_metrics(trained, ordinary)
            del trained
            net = learn.ReaderV13(**cfg)
            net.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)[
                    "model_state_dict"
                ],
                strict=True,
            )
            net.cuda().eval()
            second = learn.predictive_metrics(net, ordinary)
            require(
                all(
                    abs(first["lanes"][k][q] - second["lanes"][k][q]) < 1e-6
                    for k in ordinary
                    for q in ("ce", "mse")
                ),
                "reload",
            )
            with torch.inference_mode():
                lp = net(hard)[0].log_softmax(1)
                proof_ce = float(-(lp * hard["pi"]).sum(1).mean())
                hits = int((lp.argmax(1) == hard["pi"].argmax(1)).sum())
                rows = {}
                traces = {}
                for k, b in batches.items():
                    logit, v, *_ = net(b)
                    p = logit.masked_fill(~b["M"], -torch.inf).softmax(1).cpu().tolist()
                    preds = v.cpu().tolist()
                    probs = [px[: len(y)] for px, y in zip(p, ys[k], strict=True)]
                    rows[k] = score(ys[k], probs, preds)
                    traces[k] = dict(p=probs, v=preds, y=ys[k])
            del net
            raw = path.with_suffix(".scores")
            raw.write_text(json.dumps(traces, allow_nan=False))
            rec.update(
                seed=seed,
                treatment=m,
                loss_hash=training_loss,
                verified_reload=True,
                general=second,
                proof_ce=proof_ce,
                hits=hits,
                exact=aggregate(rows),
                prediction=digest(raw),
            )
            print(m, seed, rec["steps"], rec["exact"]["macro"], flush=True)
            result["fits"].append(rec)
            (dst / "partial.json").write_text(json.dumps(result, allow_nan=False))
    require(len({x["loss_hash"] for x in result["fits"]}) == 4, "training cells")
    result["effects"] = contrast(result["fits"])
    (dst / "TRAIN.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(ROOT / "fit")
