"""Matched, two-generation proof study. Inputs are local sealed G2/G3 assets."""

import gzip
import json
import os
from contextlib import ExitStack, closing
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from .a7_study import ROOT, C2, C3, match, orbit, sign, read
from . import (
    a6_cycle as q,
    a6_play as a,
    a6_dual as d,
    a6_report as r,
    a6_fit as f,
    dev_learning as l,
)
from .dev_replay import digest, require, fingerprint, encode
import torch

D = ROOT / "paired"
NAMES = ("M", "S")
LABEL = "L04_alpha07_matched_a"
PARENT = "b77c1f5a0bc6696d41f98e630a483846b96fec6a3634c41740477e5cf4b4505a"


def archive(path, records):
    if path.exists():
        require(read(path) == records, "conflicting archive")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(encode(records).encode(), mtime=0))
    os.replace(tmp, path)


def observe(net, proof, quiet):
    out = {}
    net.eval()
    with torch.no_grad():
        for key, xs in [("proof", proof), ("control", quiet)]:
            vals = []
            labels = []
            ce = []
            hit = []
            for i in range(0, len(xs), 64):
                b = l.build_batch(xs[i : i + 64])
                logits, v, *_ = net(b)
                require(torch.isfinite(v).all().item(), "nonfinite")
                vals.extend(v.flatten().tolist())
                labels.extend(b["z"].flatten().tolist())
                ce.extend(f.loss_terms(logits, b, v)[0].tolist())
                hit.extend(
                    (b["pi"].gather(1, logits.argmax(1, keepdim=True)) > 0)
                    .flatten()
                    .tolist()
                )
            n = len(vals)
            if key == "proof":
                require(labels == [1.0, -1.0] * (n // 2), "pair orientation")
                out[key] = dict(
                    sign(vals), values=vals, top1=sum(hit[::2]), ce=sum(ce[::2]) * 2 / n
                )
            else:
                out[key] = dict(
                    n=n,
                    mse=sum((v - z) ** 2 for v, z in zip(vals, labels)) / n,
                    ce=sum(ce) / n,
                    zero_mse=sum(z * z for z in labels) / n,
                )
    return out


def loadnet(file):
    x = torch.load(file, weights_only=True, map_location="cpu")
    net = l.ReaderV13().cuda()
    net.load_state_dict(x["model_state_dict"])
    return net, x["cfg"]


def controls(enc, games, ops):
    import chess

    out = []
    for g in games:
        if g["actors"][1] != "parent":
            continue
        op = ops[g["index"]]
        board = chess.Board()
        for m in op["moves"]:
            board.push_uci(m)
        ids = list(op["indices"])
        for t in g["turns"]:
            if (
                t["sims"]
                and not board.is_check()
                and not any(
                    board.gives_check(m) or board.is_capture(m) or m.promotion
                    for m in board.legal_moves
                )
            ):
                row = enc.read("chess", ids)
                require(orbit(row) == t["orbit"], "control input")
                out.append(
                    dict(
                        row,
                        lane="chess",
                        ply=len(ids),
                        terminal_z=g["winner"] * t["side"],
                        finished=True,
                        visit_probs=t["pi"],
                    )
                )
            board.push_uci(t["move"])
            ids.append(t["idx"])
    require(out, "quiet controls")
    return out


def train(path, parent, resume, natural, pairs, k):
    clock = perf_counter()
    path.mkdir(exist_ok=True)
    info = q.optimize(path, natural, pairs, parent, resume, k, l)
    torch.cuda.synchronize()
    info["elapsed_total"] = perf_counter() - clock
    print("FIT", path.name, info["natural"], info["candidate"], flush=True)
    return info


def joined(games, ops, enc):
    pools = {}
    for g in games:
        key = g["actors"][1]
        pools.setdefault(key, []).extend(f.rows_for(g, ops[g["index"]], enc, l))
    return pools


def duel(enc, rules, assets, ops):
    weights = {key: h for key, (_, h) in assets.items()}
    groups = {"virtual": [], "wall": []}
    prior = [h for vals in read(C3 / "exposure.gz") for h in vals]
    prior.extend(orbit(x) for x in read(ROOT / "pairs.gz"))
    for arm in NAMES:
        for g in read(D / (arm + ".gz")):
            prior.extend(t["orbit"] for t in g["turns"])
    prior = set(prior)
    with ExitStack() as st:
        srv, obs = a.setup(st, enc, assets)
        schedule = dict(
            weights=weights,
            ops=ops,
            observer=obs,
            engine=digest(q.wire()),
            source=digest(Path(__file__)),
            clocks=list(groups),
        )
        q.put(D / "registration.json", schedule)
        for i, op in enumerate(ops):
            for clock in list(groups)[:: 1 if i % 2 else -1]:
                for seat in (1, -1) if i % 2 else (-1, 1):
                    path = D / f"{clock}-{i}-{seat}.gz"
                    h = fingerprint([schedule, i, seat, clock])
                    if not path.exists():
                        g = a.run(
                            op, i, seat, NAMES, clock, enc, rules, srv, weights, obs
                        )
                        a.f.store(path, dict(game=g, hash=fingerprint(g), protocol=h))
                    g = a.f.load(path, h, op["opening_hash"], seat)
                    require(
                        g["winner"] is not None
                        and g["clock"] == clock
                        and g["actors"] == list(NAMES),
                        "incomplete duel",
                    )
                    groups[clock].append(g)
            print("DUEL", i, flush=True)
    result = {}
    pgn = []
    for clock, gs in groups.items():
        protocol = fingerprint([schedule, clock])
        overlap = sum(t["orbit"] in prior for g in gs for t in g["turns"])
        require(not overlap, "evaluation exposure")
        pgn.extend(r.replay(g, ops[g["index"]], "A7") for g in gs)
        result[clock] = dict(
            **r.stats(gs),
            overlap=overlap,
            rating=a.c.elo.rate(
                [r.row(g, protocol, weights) for g in gs],
                game="chess",
                protocol=protocol,
                anchor=weights["S"],
                candidate=weights["M"],
            ),
        )
    (D / "duel.pgn").write_text("".join(pgn))
    return result


def main():
    torch.set_num_threads(1)
    a.c.tr.configure()
    D.mkdir(exist_ok=True)
    require(
        digest(C2 / "model.pt") == PARENT
        and read(C3 / "summary.json")["fit"]["parent"] == PARENT,
        "initial",
    )
    pairs = read(d.DST / "data.gz")["train"]
    test = read(ROOT / "pairs.gz")
    require(
        digest(ROOT / "pairs.gz")
        == "e313ec3e997b6104fb044c03152eabfcdd32087ec36bcd784e4cb50be2e5bf16",
        "heldout changed",
    )
    games = read(C3 / "games.gz")
    roster = read(C3 / "roster.json")
    require(fingerprint(games) == read(C3 / "summary.json")["games"], "G3")
    stats = dict(
        source=digest(Path(__file__)),
        data=digest(ROOT / "pairs.gz"),
        parent=PARENT,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        rounds=[],
        assess={},
    )
    with (
        patch.object(a, "binary", q.wire),
        closing(l.PlanesEncoder(q.wire())) as enc,
        a.c.LegalProbe(q.wire()) as rules,
    ):
        bank = l.opening_pools(enc, q.wire(), ["chess"], LABEL)
        trainops = bank["train"]["chess"][:8]
        evalops = bank["eval"]["chess"]
        quiet = controls(enc, games[32:], roster["eval"])
        excluded = {orbit(x) for x in quiet + test}
        # Additional control exposures include all recorded previous evaluations.
        excluded.update(read(C3 / "exposure.gz")[1])
        archive(D / "quiet.gz", quiet)
        q.put(
            D / "design.json",
            dict(
                train=trainops,
                eval=evalops,
                parent=PARENT,
                control=digest(D / "quiet.gz"),
                source=stats["source"],
                proof=stats["data"],
            ),
        )
        refs = dict(G1=a.bases()["G1"][0], C2=C2 / "model.pt", C3=C3 / "model.pt")
        sources = {name: C2 for name in NAMES}
        for k in (3, 4):
            groups = {}
            metrics = {}
            counts = {}
            for name in NAMES:
                parent = sources[name] / "model.pt"
                t = perf_counter()
                if k == 3:
                    trainset = games[:32]
                    ops = roster["train"]
                else:
                    ops = trainops
                    trainset = q.play(
                        D / (name + "games"),
                        "train",
                        ops,
                        dict(G1=parent, clone=parent),
                        True,
                        enc,
                        rules,
                        l,
                    )
                    archive(D / (name + ".gz"), trainset)
                cost = perf_counter() - t
                require(
                    len(trainset) == 32
                    and not excluded.intersection(
                        t["orbit"] for g in trainset for t in g["turns"]
                    ),
                    "train exposure",
                )
                groups[name] = joined(trainset, ops, enc)
                metrics[name] = dict(
                    generation_s=cost if k == 4 else None,
                    stats=r.stats(trainset),
                    games=fingerprint(trainset),
                    sf_results=dict(
                        Counter(
                            str(g["winner"] * g["seat"])
                            for g in trainset
                            if g["actors"][1] == "sf"
                        )
                    ),
                )
            rows = match(groups)
            fits = {}
            for name in NAMES:
                start = sources[name]
                path = D / (name + str(k))
                labels = {orbit(x) for x in groups[name]["sf"]}
                counts[name] = dict(
                    selfplay=len(groups[name]["clone"]),
                    sf=len(groups[name]["sf"]),
                    sf_selected=sum(orbit(x) in labels for x in rows[name]),
                    unique=len({orbit(x) for x in rows[name]}),
                )
                archive(D / f"{name}{k}.gz", rows[name])
                fits[name] = train(
                    path, start / "model.pt", start / "resume.pt", rows[name], pairs, k
                )
                sources[name] = path
                refs[path.name] = path / "model.pt"
            require(fits["M"]["order"] == fits["S"]["order"], "batch order")
            stats["rounds"].append(dict(metrics=metrics, counts=counts, fit=fits))
        assets = {n: (refs[n + "4"], digest(refs[n + "4"])) for n in NAMES}
        for name, file in refs.items():
            net, _ = loadnet(file)
            stats["assess"][name] = observe(net, test, quiet)
            print(name, sign(stats["assess"][name]["proof"]["values"]), flush=True)
            del net
        (D / "values.json").write_text(encode(stats))
        stats["duel"] = duel(enc, rules, assets, evalops)
        (D / "result.json").write_text(json.dumps(stats, indent=1, allow_nan=False))
        print("DONE", digest(D / "result.json"), flush=True)


if __name__ == "__main__":
    main()
