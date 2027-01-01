"""Supervised training cycle. One explicit generation number per invocation."""

from contextlib import closing, ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import re
import shutil
from time import monotonic
from unittest.mock import patch
from quartz import panel_elo as pe, target_pool
from . import (
    a6_play as a,
    a6_fit as f,
    a6_state as journal,
    a6_dual as dual,
    a6_proof as p,
    a6_report as rep,
)
from .dev_replay import require, digest, fingerprint, encode


def wire():
    q = Path(os.environ["B2"]) / "alpha06-wire/target/release/mcts_demo"
    require(digest(q) == a.c.tr.read(p.DOC / "WIRE.json")["after"], "server drift")
    return q


def permit(prior, model, excluded, seal=None):
    """A direct cohort assessment may end mixed data generation forever."""
    require(type(prior) is bool, "unknown eligibility")
    if not prior or seal is None:
        return prior
    ledger, witness, target, receipt = seal
    require(
        ledger["spec"]["game"] == "chess"
        and ledger["spec"]["target"] == 1000
        and pe._digest(ledger["spec"]) == pe._sha(target),
        "wrong pool",
    )
    require(set(excluded) <= set(ledger["exclusions"]), "unverified exclusions")
    result = target_pool.audit(**ledger, witness=witness)
    require(result["receipt"] == pe._sha(receipt), "untrusted result")
    cross = result["first_crossing"]
    if cross:
        require(cross["candidate"] == model, "different checkpoint")
    return cross is None


def jobs(ops, role, external, parent):
    require(role in ("train", "eval") and type(external) is bool, "job type")
    if role == "train":
        opps = ["clone"] + (["sf"] if external else [])
    else:
        opps = ["random", "G0", "G1"] + (["parent"] if parent else [])
    for i, op in enumerate(ops):
        for opp in opps if i % 2 else opps[::-1]:
            for seat in (1, -1) if i % 2 else (-1, 1):
                yield i, op, seat, ("G1" if role == "train" else "child", opp)


def play(directory, role, ops, assets, external, enc, rules, learn):
    directory.mkdir(exist_ok=True)
    files = {k: digest(v) for k, v in assets.items()}
    setup = {k: (path, files[k]) for k, path in assets.items()}
    transcript = []
    with ExitStack() as st:
        services, obs = a.setup(st, enc, setup)
        sf = a.opponent(st, role == "train" and external)
        for j, (i, op, side, pair) in enumerate(
            jobs(ops, role, external, "parent" in assets)
        ):
            path = directory / f"{j:03}.gz"
            binding = fingerprint(
                [
                    op,
                    pair,
                    side,
                    files,
                    obs,
                    digest(a.binary()),
                    role,
                    external,
                    digest(Path(__file__)),
                ]
            )
            if not path.exists():
                game = a.run(
                    op, i, side, pair, "virtual", enc, rules, services, files, obs, sf
                )
                a.f.store(
                    path, dict(protocol=binding, game=game, hash=fingerprint(game))
                )
            game = a.f.load(path, binding, op["opening_hash"], side)
            require(
                game["winner"] is not None
                and game["actors"] == list(pair)
                and game["clock"] == "virtual",
                "unfinished",
            )
            rep.replay(game, op, role)
            transcript.append(game)
            print(role, j, side, pair, game["winner"], len(game["moves"]), flush=True)
    return transcript


def optimize(path, natural, pairs, model, resume, k, learn):
    import torch

    torch.manual_seed(p.SEED)
    init = torch.load(model, map_location="cpu", weights_only=True)
    net = learn.ReaderV13().cuda()
    net.load_state_dict(init["model_state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=learn.LR)
    if resume:
        old = torch.load(resume, map_location="cpu", weights_only=True)
        require(
            old["model"] == digest(model) and old["generation"] == k - 1,
            "restore model",
        )
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["cpu"])
        torch.cuda.set_rng_state(old["cuda"])
    order = torch.randperm(len(natural) + len(pairs), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    losses = []
    # Bound host-to-device allocation by a single batch.
    data = natural + pairs
    for ids in order.split(learn.BATCH_SZ):
        indices = ids.tolist()
        b = learn.build_batch([data[i] for i in indices])
        b["policy"] = torch.tensor(
            [float(i < len(natural) or (i - len(natural)) % 2 == 0) for i in indices],
            device="cuda",
        )
        losses.extend(
            dual.train(net, b, torch.arange(len(indices), device="cuda"), opt)
        )
    elapsed = monotonic() - start
    peak = torch.cuda.max_memory_allocated()
    weights = path / "model.pt"
    torch.save(dict(model_state_dict=net.state_dict(), cfg=init["cfg"]), weights)
    torch.save(
        dict(
            generation=k,
            model=digest(weights),
            optimizer=opt.state_dict(),
            order=order,
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
        ),
        path / "resume.pt",
    )
    fresh = torch.load(weights, map_location="cpu", weights_only=True)
    require(
        all(
            torch.equal(t.cpu(), fresh["model_state_dict"][key])
            for key, t in net.state_dict().items()
        ),
        "reload",
    )
    y = learn.build_batch(
        json.loads(gzip.decompress((dual.DST / "data.gz").read_bytes()))["test"]
    )
    net.eval()
    with torch.no_grad():
        v = net(y)[1]
        score = dict(
            sign=int((v * y["z"] > 0).sum().item()),
            order=int((v[::2] > v[1::2]).sum().item()),
            mse=(v - y["z"]).square().mean().item(),
            mean_pos=v[::2].mean().item(),
            mean_neg=v[1::2].mean().item(),
        )
    return dict(
        parent=digest(model),
        candidate=digest(weights),
        losses=losses,
        peak=peak,
        time=elapsed,
        order=fingerprint(order.tolist()),
        natural=len(natural),
        proof=len(pairs),
        proof_test=score,
    )


def put(path, data):
    raw = encode(data).encode()
    if path.exists():
        require(path.read_bytes() == raw, "conflicting immutable record")
        return
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as fp:
        fp.write(raw)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def snapshot(stores, last, generation, meta, files, allowed):
    token = journal.save(
        *stores,
        generation=generation,
        metadata=meta,
        files=files,
        opponent_allowed=allowed,
        previous=last["receipt"] if last else None,
    )
    current = journal.load(*stores, expected=token)
    require(not current["degraded"], "bad save")
    return current


def cycle(k, run, stores, seal=None):
    import torch
    from . import dev_learning as learn

    a.c.tr.configure()
    torch.set_num_threads(1)
    head = journal.load(*stores)
    anchors = a.bases()
    proof = dual.DST / "data.gz"
    require(digest(proof) == a.c.tr.read(p.DOC / "DUAL.json")["data"], "proof drift")
    active = digest(a.binary())
    protocol = fingerprint(
        [
            active,
            "chess",
            4,
            "8-ply legal openings",
            "Plastic CTM",
            a.RAND,
            *[digest(Path(x.__file__)) for x in [a, f, dual, journal, pe]],
            digest(Path(__file__)),
        ]
    )
    base = dict(
        game="chess",
        protocol=protocol,
        anchors=dict(
            random=a.RAND, initial=anchors["G0"][1], incumbent=anchors["G1"][1]
        ),
    )
    if head is None:
        require(k == 1 and not list(run.glob("round-*")), "missing prior")
        head = snapshot(
            stores,
            None,
            0,
            dict(
                protocol=protocol,
                train_ids=[],
                eval_ids=[],
                replay_ids=[],
                attempts=[],
                last=None,
            ),
            {"model.pt": anchors["G1"][0]},
            True,
        )
    meta = head["metadata"]
    require(not head["degraded"] and protocol == meta["protocol"], "campaign changed")
    if head["generation"] == k:
        print("ALREADY SEALED", head["receipt"], flush=True)
        return
    require(k == head["generation"] + 1, "generation gap")
    model = head["files"]["model.pt"]
    allowed = permit(
        head["opponent_allowed"],
        digest(model),
        meta["train_ids"] + meta["eval_ids"],
        seal,
    )
    if not allowed and head["opponent_allowed"]:
        head = snapshot(
            stores, head, k - 1, dict(meta, cutoff=seal[3]), head["files"], False
        )
    folder = run / f"round-{k:05}"
    folder.mkdir(exist_ok=True)
    # Same hash is used for an opening throughout the exposure registry.
    with (
        closing(learn.PlanesEncoder(a.binary())) as enc,
        a.c.LegalProbe(a.binary()) as rules,
    ):
        start = monotonic()
        bank = learn.opening_pools(
            enc, a.binary(), ["chess"], f"L04_alpha06_{run.name}_{k}"
        )
        tr, ev = [bank[r]["chess"][:8] for r in ("train", "eval")]
        train_ids, eval_ids = [
            [fingerprint(o["moves"]) for o in ops] for ops in (tr, ev)
        ]
        require(
            len(set(train_ids + eval_ids) - set(meta["train_ids"] + meta["eval_ids"]))
            == 16,
            "exposed opening",
        )
        put(
            folder / "roster.json",
            dict(
                train=tr,
                eval=ev,
                external=allowed,
                parent=digest(model),
                previous=head["receipt"],
            ),
        )
        train = play(
            folder / "train",
            "train",
            tr,
            dict(G1=model, clone=model),
            allowed,
            enc,
            rules,
            learn,
        )
        elapsed = monotonic() - start
        rows = []
        counts = {}
        for g in train:
            subset = f.rows_for(g, tr[g["index"]], enc, learn)
            source = g["actors"][1]
            counts[source] = counts.get(source, 0) + len(subset)
            rows.extend(subset)
        require(rows and (not allowed or counts.get("sf", 0) > 0), "no training data")
        paired = json.loads(gzip.decompress(proof.read_bytes()))

        def key(r):
            return learn.symmetry_orbit_key_v174("chess", r)[2]

        exposed = {t["orbit"] for g in train for t in g["turns"]}
        require(not exposed.intersection(map(key, paired["test"])), "tactical exposure")
        exposed.update(map(key, paired["train"] + paired["test"]))
        info = optimize(
            folder,
            rows,
            paired["train"],
            model,
            head["files"].get("resume.pt"),
            k,
            learn,
        )
        info.update(train_seconds=elapsed, counts=counts)
        child = folder / "model.pt"
        other = digest(model) if k > 1 else None
        reg = pe.registration(
            **base,
            candidate=digest(child),
            checkpoint=k,
            openings=eval_ids,
            rolling=other,
            previous=meta["last"],
        )
        for root in stores:
            put(root / f"registration-{k:05}.json", dict(registration=reg))
        sources = dict(child=child, G0=anchors["G0"][0], G1=anchors["G1"][0])
        if other:
            sources["parent"] = model
        start = monotonic()
        test = play(folder / "eval", "eval", ev, sources, False, enc, rules, learn)
        info["eval_seconds"] = monotonic() - start
    old = set()
    prev = set()
    if "exposure.gz" in head["files"]:
        old, prev = map(
            set, json.loads(gzip.decompress(head["files"]["exposure.gz"].read_bytes()))
        )
    evaluated = {t["orbit"] for g in test for t in g["turns"]}
    require(
        not (exposed | old) & (evaluated | prev) and not evaluated & prev,
        "cross-round exposure",
    )
    (folder / "exposure.gz").write_bytes(
        gzip.compress(
            encode([sorted(old | exposed), sorted(prev | evaluated)]).encode(), mtime=0
        )
    )
    labels = dict(random=a.RAND, **{key: digest(v) for key, v in sources.items()})
    trial = dict(
        checkpoint=k,
        candidate=digest(child),
        openings=eval_ids,
        rolling=other,
        rows=[rep.row(g, protocol, labels) for g in test],
    )
    attempts = meta["attempts"] + [trial]
    ledger = dict(**base, attempts=attempts)
    rating = pe.campaign(**ledger)
    entry = rating["attempts"][-1]
    require(
        entry["registration"] == reg and len(test) == (64 if other else 48),
        "incomplete",
    )
    out = dict(
        generation=k,
        external=allowed,
        engine=active,
        fit=info,
        training=len(train),
        evaluation=len(test),
        games=fingerprint(train + test),
        panel=entry,
        automatic_promotion=False,
    )
    (folder / "games.gz").write_bytes(
        gzip.compress(encode(train + test).encode(), mtime=0)
    )
    for file, obj in [("ledger.json", ledger), ("summary.json", out)]:
        put(folder / file, obj)
    assets = {
        key: folder / key
        for key in [
            "model.pt",
            "resume.pt",
            "roster.json",
            "games.gz",
            "ledger.json",
            "summary.json",
            "exposure.gz",
        ]
    }
    meta = dict(
        meta,
        train_ids=meta["train_ids"] + train_ids,
        eval_ids=meta["eval_ids"] + eval_ids,
        replay_ids=train_ids,
        attempts=attempts,
        last=rating["receipt"],
    )
    state = snapshot(stores, head, k, meta, assets, allowed)
    print("SEALED", state["receipt"], out["fit"], entry["panel"], flush=True)


def main():
    name = os.environ["A6_RUN"]
    k = int(os.environ["A6_GEN"])
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}", name) and k >= 1, "run ID")
    backup = Path(os.environ["Z"]) / "alpha06/live" / name
    run = Path(os.environ["B2"]) / "alpha06-sessions" / name
    local = p.ROOT / "sessions" / name
    require(Path("/media", Path.home().name, "backup").is_mount(), "backup unavailable")
    require(Path(os.environ["Z"]).stat().st_dev != p.ROOT.stat().st_dev, "single disk")
    run.mkdir(parents=True, exist_ok=True)
    seal = None
    if os.environ.get("A6_TARGET"):
        seal = (
            a.c.tr.read(Path(os.environ["A6_TARGET"])),
            a.c.tr.read(Path(os.environ["A6_WITNESS"])),
            os.environ["A6_POOL_SHA"],
            os.environ["A6_RECEIPT"],
        )
    with (run / "lock").open("a") as lock, patch.object(a, "binary", wire):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(shutil.disk_usage(run).free > 500_000_000, "disk")
        cycle(k, run, (local, backup), seal)


if __name__ == "__main__":
    main()
