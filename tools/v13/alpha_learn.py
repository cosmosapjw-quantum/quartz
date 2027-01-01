"""Alpha.2 PR self-training. Retain original visits and derive a separate proof target."""

from contextlib import closing
import gzip
import json
from math import fsum
import os
from pathlib import Path
from statistics import mean
from . import joint_heads as h, proto_override as defense
from .dev_replay import A, BIN, BINARY, DEV, OUT, digest, fingerprint, require
from .paid_train import SEEDS

ROOT = OUT / "alpha02/learn"
OLD = h.ROOT / "repeat1"
PIN = "d05ee7c9d2b5dd2b959dc3756e6040dbbcf2d55c17b592664ebe2954699f8642"
PROTOCOL = "0ecf66a3122680c8c92c16d286f44f5ab948ba786f4113e4024b0aa84fc1cca7"
MODES = ("OO", "CC", "PR")


def condition(legal, visits, bounds):
    """Project away strictly dominated actions. Preserve ties and all-lost cases."""
    require(
        legal
        and len(legal) == len(set(legal))
        and all(type(i) is int and i >= 0 for i in legal)
        and [x[0] for x in bounds] == legal
        and all(
            type(a) is int and type(lo) is int and type(u) is int and -1 <= lo <= u <= 1
            for a, lo, u in bounds
        ),
        "bounds",
    )
    require(
        len(dict(visits)) == len(visits)
        and all(
            type(i) is int and i in legal and type(p) in (float, int) and 0 <= p <= 1
            for i, p in visits
        )
        and abs(fsum(p for i, p in visits) - 1) < 1e-5,
        "mass",
    )
    floor = max(lo for a, lo, u in bounds)
    alive = {a for a, lo, u in bounds if u >= floor}
    if all(i in alive or p == 0 for i, p in visits):
        return visits
    z = fsum(p for i, p in visits if i in alive)
    if z == 0:
        return [[i, 1 / len(alive)] for i in legal if i in alive]
    return [[i, p / z] for i, p in visits if i in alive and p > 0]


def defenses(rows):
    from .l02_architectures import PlanesEncoder

    game = h.f.LANE
    with gzip.open(h.f.PANEL / (game + ".jsonl.gz"), "rt") as fp:
        games = {
            p["gid"]: g
            for p in map(json.loads, fp)
            if p["role"] == "train"
            for g in p["games"]
            if g["arm"] == A
        }
    with closing(PlanesEncoder(BIN)) as enc:
        for i, r in enumerate(rows):
            g = games[r["game_id"]]
            require(r in g["rows"], "training row")
            moves = g["moves"][: r["ply"]]
            p = r["player"]
            candidates = defense.lines(moves, -p)
            if len(candidates) != 1 or candidates[0] not in r["legal"]:
                continue
            counter = [0]

            def after(*actions, history=moves, calls=counter):
                calls[0] += 1
                return enc.read(game, [*history, *actions])

            root = after()
            require(root["legal"] == r["legal"] and root["player"] == p, "rule")
            a = candidates[0]
            cert = defense.trace(root, a, r["visit_probs"], after)
            if cert["certified_defense"] is not None:
                yield dict(
                    i=i,
                    moves=moves,
                    chosen=r["chosen_idx"],
                    defense=a,
                    queries=counter[0],
                    visits=r["visit_probs"],
                )


def derive(train, tr):
    lane = h.f.LANE
    values = h.labels(train)
    cc = {k: list(rows) for k, rows in train.items()}
    cc[lane][-9:] = [dict(r, visit_probs=h.f.policy("proof", r, c)) for r, c in tr]
    for k, rr in values.items():
        cc[k] = [
            dict(r, terminal_z=x["target"]) for r, x in zip(train[k], rr, strict=True)
        ]
    pr = {k: list(rows) for k, rows in cc.items()}
    records = []
    for k, rr in values.items():
        for r, x in zip(cc[k], rr, strict=True):
            q = condition(r["legal"], r["visit_probs"], x["bounds"])
            if q != r["visit_probs"]:
                pr[k][x["i"]] = dict(r, visit_probs=q)
                records.append(
                    dict(lane=k, i=x["i"], visits=r["visit_probs"], target=q)
                )
    defenses15 = list(defenses(train[lane]))
    require(
        {x["i"] for x in defenses15}.issuperset(
            range(len(train[lane]) - 9, len(train[lane]))
        ),
        "missing defense",
    )
    for x in defenses15:
        r = cc[lane][x["i"]]
        q = [[x["defense"], 1.0]]
        if dict(r["visit_probs"]).get(x["defense"], 0) < 1.0:
            pr[lane][x["i"]] = dict(r, visit_probs=q)
            records.append(dict(lane=lane, i=x["i"], visits=r["visit_probs"], target=q))
    require(records, "empty intervention")
    return dict(OO=train, CC=cc, PR=pr), dict(
        values=values, defenses=defenses15, records=records
    )


def build(learn, cohorts):
    """Reuse the original packed graph. Re-encode only rows whose targets changed."""
    import torch

    base = cohorts["OO"]
    packets = {k: learn.build_batch(rr) for k, rr in base.items()}
    data = {"OO": packets}
    for mode in ("CC", "PR"):
        new = packets.copy()
        for k, rows in cohorts[mode].items():
            ids = [i for i, r in enumerate(rows) if r is not base[k][i]]
            if not ids:
                continue
            packet = packets[k]
            new[k] = packet.copy()
            changed = learn.build_batch([rows[i] for i in ids])
            for name in ("pi", "z"):
                new[k][name] = packet[name].clone()
                target = new[k][name]
                if name == "pi":
                    target[ids] = 0
                    target[ids, : changed["pi"].shape[1]] = changed["pi"]
                else:
                    target[ids] = changed[name]
            require(
                torch.isfinite(new[k]["pi"]).all().item() and bool(new[k]["end"].all()),
                "target",
            )
        data[mode] = new
    return data


def run(dst):
    import torch
    from . import dev_learning as learn
    from collections import Counter

    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "workspace")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(
        digest(ROOT / "protocol.md") == PROTOCOL
        and digest(OLD / "TRAIN.json") == PIN
        and digest(h.verify.PANEL) == h.verify.PIN
        and digest(BIN) == BINARY
        and torch.cuda.is_available()
        and (learn.LR, learn.EPOCHS, learn.BATCH_SZ) == (0.001, 5, 64),
        "protocol",
    )
    ref = json.loads((OLD / "TRAIN.json").read_text())
    dst.mkdir()
    f = h.f
    train, test, tr, ev = f.panel()
    train[f.LANE].extend(r for r, c in tr)
    require(
        fingerprint(train) == ref["training"] and fingerprint(test) == ref["test"],
        "fixed samples",
    )
    cohorts, cert = derive(train, tr)
    require(
        digest(OLD / "labels.json") == ref["labels"]
        and cert["values"] == json.loads((OLD / "labels.json").read_text()),
        "prior labels",
    )
    (dst / "labels.json").write_text(json.dumps(cert, allow_nan=False))
    changed = dict(Counter(r["lane"] for r in cert["records"]))
    print("certified changes", changed, flush=True)
    data = build(learn, cohorts)
    hashes = {
        m: fingerprint(
            {k: [g["z"].tolist(), g["pi"].tolist()] for k, g in cells.items()}
        )
        for m, cells in data.items()
    }
    require(
        len(set(hashes.values())) == 3
        and all(
            x["loss_hash"] == hashes[x["treatment"]]
            for x in ref["fits"]
            if x["treatment"] in hashes
        ),
        "arms",
    )
    ordinary = {k: learn.evaluation_batch(rows) for k, rows in test.items()}
    hard = learn.build_batch([dict(r, visit_probs=c["target"]) for r, c in ev])
    batches, ys, checked = h.exact(learn, train, h.verify.PANEL, dst)
    require(checked == ref["heldout"], "heldout drift")
    result = dict(
        **DEV,
        source=digest(Path(__file__)),
        plan=PROTOCOL,
        prior=PIN,
        trainer=digest(Path(h.t.__file__)),
        defense=digest(Path(defense.__file__)),
        training=ref["training"],
        test=ref["test"],
        training_panel=ref["training_panel"],
        panel=h.verify.PIN,
        binary=BINARY,
        gate=h.GATE_SHA,
        rows=3025,
        ordinary=3542,
        heldout=checked,
        seeds=SEEDS,
        labels=digest(dst / "labels.json"),
        certified15=len(cert["defenses"]),
        changed=changed,
        queries=sum(x["queries"] for x in cert["defenses"]),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        fits=[],
    )
    for i, seed in enumerate(SEEDS):
        for m in MODES[i:] + MODES[:i]:
            source = data[m]
            training_loss = hashes[m]
            path = dst / f"{seed}-{m}.pt"
            trained, cfg, rec = h.train_reader(learn, source, seed, path)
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
                    rows[k] = h.score(ys[k], probs, preds)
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
                exact=h.aggregate(rows),
                prediction=digest(raw),
            )
            print(m, seed, rec["steps"], rec["exact"]["macro"], flush=True)
            result["fits"].append(rec)
            (dst / "partial.json").write_text(json.dumps(result, allow_nan=False))
    for s in SEEDS:
        runs = [x for x in result["fits"] if x["seed"] == s]
        require(
            len({(x["order"], x["initial"], x["steps"]) for x in runs}) == 1
            and runs[0]["steps"] == 255,
            "budget",
        )
    result["macro"] = {
        m: {
            metric: mean(
                x["exact"]["macro"][metric]
                for x in result["fits"]
                if x["treatment"] == m
            )
            for metric in ("regret", "soft", "mse")
        }
        for m in MODES
    }
    (dst / "TRAIN.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (dst / "partial.json").unlink()


if __name__ == "__main__":
    run(ROOT / "fit")
