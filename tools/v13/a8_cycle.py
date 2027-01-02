"""Supervised A8 cycle: pure natural neural value training + exact search facts.

External opponent retirement is gated by a sealed Stockfish UCI_Elo=1320
campaign targeting Elo 1000 (`sf_1000`, p* = 1 / (1 + 10^0.8) ~= 0.136807).
"""

from contextlib import closing, ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import random
import re
import shutil
from time import monotonic, monotonic_ns
from unittest.mock import patch

from quartz import chess_stockfish, panel_elo as pe, stability
from . import (
    a6_cycle as q,
    a6_dual as dual,
    a6_fit as f,
    a6_play as a,
    a6_proof as p,
    a6_report as rep,
    a7_recovery as rec,
)
from .dev_replay import digest, encode, fingerprint, require

ENGINE = "4fd993674ce5b6f05184a67632b2d00cdea9def180bccadd02f3619c477f5099"
SF_TARGET = 1000
MAX_PLIES_SAFE = 600


def binary() -> Path:
    exe = Path(os.environ["B2"]) / "a8/release/mcts_demo"
    require(digest(exe) == ENGINE, "A8 engine changed")
    return exe


def permit(prior, model, excluded, seal):
    """Retire external Stockfish games once verified `sf_1000` is crossed."""
    require(type(prior) is bool, "cutoff")
    if not prior or seal is None:
        return prior
    campaign, witness, spec, receipt = seal
    report = chess_stockfish.audit(
        campaign,
        witness,
        candidate=model,
        spec=spec,
        receipt=receipt,
        excluded=excluded,
    )
    require(
        report["spec"]["target"] == SF_TARGET
        and report["spec"]["stockfish_sha256"] == digest(Path(os.environ["SF"])),
        "stockfish anchor mismatch",
    )
    return not report["sf_1000"]


def target(env):
    keys = ("A8_SF_CAMPAIGN", "A8_SF_WITNESS", "A8_SF_SPEC_SHA", "A8_SF_RECEIPT")
    if not any(k in env for k in keys):
        return None
    require(all(env.get(k) for k in keys), "partial stockfish target")
    return (
        chess_stockfish._read(Path(env[keys[0]])),
        chess_stockfish._read(Path(env[keys[1]])),
        env[keys[2]],
        env[keys[3]],
    )


def play_game(
    op,
    i,
    seat,
    actors,
    clock,
    enc,
    rules,
    services,
    weights,
    osh,
    sf=None,
    *,
    claim_draw_policy=True,
    certify_tactical_facts=True,
    max_plies=MAX_PLIES_SAFE,
    sf_limit=None,
):
    """Run one chess game with A8 search-fact / draw-claim separation."""
    import chess
    import chess.engine
    from .dev_learning import symmetry_orbit_key_v174

    b = chess.Board()
    ids = list(op["indices"])
    moves = list(op["moves"])
    for m in moves:
        b.push_uci(m)
    turns = []
    for srv in services.values():
        require(
            srv[0].send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "reset",
        )
    gid = object()
    claimed_draw = False
    while True:
        state = enc.read("chess", ids)
        z = a.c.outcome(b, state)
        if z is not None or len(ids) >= max_plies:
            break
        side = 1 if b.turn else -1
        require(state["player"] == side, "side")
        who = actors[0 if side == seat else 1]
        seed = 9200000 + i * 4096 + len(ids) + (1024 if seat < 0 else 0)
        table = rules.read("chess", moves)
        a.c.legal(b, table, state["legal"])
        pi = None
        sims = blocks = 0
        fact = None
        if who in ("sf", "random"):
            before = monotonic_ns()
            if who == "sf":
                require(sf is not None, "opponent forbidden")
                lim = sf_limit or chess.engine.Limit(time=0.008)
                mv = sf.play(b, lim, game=gid).move.uci()
            else:
                mv = random.Random(seed).choice(sorted(table.values()))
            ns = monotonic_ns() - before
            idx = {v: k for k, v in table.items()}[mv]
        else:
            req = a.d.request("chess", moves, a.d.A, seed, True, clock)
            if clock == "virtual":
                req["virtual_clock_blocks"] = 4
            if claim_draw_policy:
                req["claim_draw_policy"] = True
            if certify_tactical_facts:
                req["certify_tactical_facts"] = True
            service = services[who]
            result = a.c.arena.c.c.play.send(service, req)
            ns = result["e2e_ns"]
            r = result["response"]
            idx, mv = r["chosen_idx"], r["move_str"]
            pi, sims, blocks = r["visit_probs"], r["sims_total"], r["blocks"]
            fact = r.get("tactical_fact")
            require(
                r["clock"] == clock
                and r["evaluator_sha256"] == weights[who]
                and r["observer_sha256"] == osh
                and r["controller_mode"] == a.d.A
                and r["budget_us"] == 8000
                and table[idx] == mv
                and (clock != "virtual" or 0 <= blocks <= 4),
                "search contract",
            )
            if sims:
                require(
                    len(pi) == len(dict(pi))
                    and all(act in table and 0 <= pr <= 1 for act, pr in pi)
                    and abs(sum(pr for _, pr in pi) - 1) < 1e-5,
                    "visits",
                )
        turns.append(
            dict(
                actor=who,
                side=side,
                idx=idx,
                move=mv,
                seed=seed,
                pi=pi,
                sims=sims,
                blocks=blocks,
                ns=ns,
                orbit=symmetry_orbit_key_v174("chess", state)[2],
                position=fingerprint(b.epd()),
                fact=fact,
            )
        )
        moves.append(mv)
        ids.append(idx)
        b.push_uci(mv)
        if fact and fact.get("claim_draw") and b.outcome(claim_draw=False) is None:
            if b.can_claim_draw():
                claimed_draw = True
                z = 0
                break
    termination = (
        "CLAIM_DRAW"
        if claimed_draw
        else (b.outcome(claim_draw=False).termination.name if z is not None else None)
    )
    return dict(
        index=i,
        seat=seat,
        actors=list(actors),
        clock=clock,
        opening=op["opening_hash"],
        winner=z,
        moves=moves,
        turns=turns,
        termination=termination,
    )


def replay_game(g, op, mode):
    """Validate and render PGN, permitting verified FIDE CLAIM_DRAW endings."""
    import chess
    import chess.pgn
    import io

    if g["termination"] != "CLAIM_DRAW":
        return rep.replay(g, op, mode)
    b = chess.Board()
    require(g["moves"] == op["moves"] + [t["move"] for t in g["turns"]], "full game")
    for m in op["moves"]:
        b.push_uci(m)
    for t in g["turns"]:
        require(
            not b.is_game_over(claim_draw=False)
            and t["side"] == (1 if b.turn else -1)
            and t["position"] == fingerprint(b.epd())
            and t["actor"] == g["actors"][int(t["side"] != g["seat"])],
            "replay",
        )
        b.push_uci(t["move"])
    require(
        g["winner"] == 0
        and b.outcome(claim_draw=False) is None
        and b.can_claim_draw(),
        "invalid claim draw replay",
    )
    z = chess.pgn.Game.from_board(b)
    x, y = g["actors"][:: g["seat"]]
    z.headers.update(
        White=x,
        Black=y,
        Round=str(1 + g["index"]),
        Event=f"Quartz A8 {mode} {g['clock']}",
        Date="2027.01.02",
        Result="1/2-1/2",
        Termination="claim draw",
    )
    s = str(z) + "\n\n"
    u = chess.pgn.read_game(io.StringIO(s))
    require(
        not u.errors
        and u.headers["Result"] == "1/2-1/2"
        and [m.uci() for m in u.mainline_moves()] == g["moves"],
        "PGN",
    )
    return s


def rows_for_a8(g, op, enc, learn):
    """Extract natural training rows from an A8 game, verifying CLAIM_DRAW endings."""
    import chess

    ids = list(op["indices"])
    board = chess.Board()
    for move in op["moves"]:
        board.push_uci(move)
    items = []
    for t in g["turns"]:
        require(
            t["side"] == (1 if board.turn else -1)
            and t["actor"] == g["actors"][int(t["side"] != g["seat"])],
            "actor",
        )
        if t["actor"] in ("G1", "clone") and t["sims"] > 0:
            row = enc.read("chess", ids)
            require(
                t["orbit"] == learn.symmetry_orbit_key_v174("chess", row)[2]
                and row["player"] == t["side"]
                and t["idx"] in row["legal"]
                and all(k in row["legal"] and 0 <= v <= 1 for k, v in t["pi"])
                and abs(sum(q for _, q in t["pi"]) - 1) < 1e-5,
                "target",
            )
            items.append(
                dict(
                    row,
                    lane="chess",
                    ply=len(ids),
                    finished=True,
                    visit_probs=t["pi"],
                    terminal_z=g["winner"] * t["side"],
                )
            )
        board.push_uci(t["move"])
        ids.append(t["idx"])
    if g["termination"] == "CLAIM_DRAW":
        require(
            g["winner"] == 0
            and board.outcome(claim_draw=False) is None
            and board.can_claim_draw(),
            "invalid claim draw terminal",
        )
    else:
        require(
            a.c.outcome(board, enc.read("chess", ids)) == g["winner"],
            "target terminal",
        )
    return items


def play_batch(directory, role, ops, assets, external, enc, rules, learn):
    directory.mkdir(exist_ok=True)
    files = {k: digest(v) for k, v in assets.items()}
    setup = {k: (path, files[k]) for k, path in assets.items()}
    transcript = []
    with ExitStack() as st:
        services, obs = a.setup(st, enc, setup)
        sf = a.opponent(st, role == "train" and external)
        for j, (i, op, side, pair) in enumerate(
            q.jobs(ops, role, external, "parent" in assets)
        ):
            path = directory / f"{j:03}.gz"
            binding = fingerprint(
                [
                    op,
                    pair,
                    side,
                    files,
                    obs,
                    digest(binary()),
                    role,
                    external,
                    "a8-facts-v1",
                    digest(Path(__file__)),
                ]
            )
            if not path.exists():
                game = play_game(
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
            replay_game(game, op, role)
            transcript.append(game)
            print(role, j, side, pair, game["winner"], len(game["moves"]), flush=True)
    return transcript


def optimize_natural(path, natural, model, resume, k, learn):
    """Train ReaderV13 purely on natural game outcomes (no synthetic +/-1 proofs)."""
    import torch

    require(len(natural) > 0, "empty natural dataset")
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
    order = torch.randperm(len(natural), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    losses = []
    for ids in order.split(learn.BATCH_SZ):
        indices = ids.tolist()
        b = learn.build_batch([natural[i] for i in indices])
        b["policy"] = torch.ones(len(indices), device="cuda")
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
        proof=0,
        proof_test=score,
    )


def a8_cycle(k, run, stores, seal=None):
    import torch
    from . import a6_state as journal, dev_learning as learn

    a.c.tr.configure()
    torch.set_num_threads(1)
    head = journal.load(*stores)
    anchors = a.bases()
    proof = dual.DST / "data.gz"
    require(digest(proof) == a.c.tr.read(p.DOC / "DUAL.json")["data"], "proof drift")
    active = digest(binary())
    protocol = fingerprint(
        [
            active,
            "chess",
            4,
            "8-ply legal openings",
            "Plastic CTM",
            "a8-natural-value-plus-facts",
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
        head = q.snapshot(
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
        head = q.snapshot(
            stores, head, k - 1, dict(meta, cutoff=seal[3]), head["files"], False
        )
    folder = run / f"round-{k:05}"
    folder.mkdir(exist_ok=True)
    with (
        closing(learn.PlanesEncoder(binary())) as enc,
        a.c.LegalProbe(binary()) as rules,
    ):
        start = monotonic()
        bank = learn.opening_pools(
            enc, binary(), ["chess"], f"L04_alpha08_{run.name}_{k}"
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
        q.put(
            folder / "roster.json",
            dict(
                train=tr,
                eval=ev,
                external=allowed,
                parent=digest(model),
                previous=head["receipt"],
            ),
        )
        train = play_batch(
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
            subset = rows_for_a8(g, tr[g["index"]], enc, learn)
            source = g["actors"][1]
            counts[source] = counts.get(source, 0) + len(subset)
            rows.extend(subset)
        require(rows and (not allowed or counts.get("sf", 0) > 0), "no training data")
        paired = json.loads(gzip.decompress(proof.read_bytes()))

        def key(r):
            return learn.symmetry_orbit_key_v174("chess", r)[2]

        exposed = {t["orbit"] for g in train for t in g["turns"]}
        require(not exposed.intersection(map(key, paired["test"])), "tactical exposure")
        info = optimize_natural(
            folder,
            rows,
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
            q.put(root / f"registration-{k:05}.json", dict(registration=reg))
        sources = dict(child=child, G0=anchors["G0"][0], G1=anchors["G1"][0])
        if other:
            sources["parent"] = model
        start = monotonic()
        test = play_batch(folder / "eval", "eval", ev, sources, False, enc, rules, learn)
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
        natural_only_value=True,
    )
    (folder / "games.gz").write_bytes(
        gzip.compress(encode(train + test).encode(), mtime=0)
    )
    for file, obj in [("ledger.json", ledger), ("summary.json", out)]:
        q.put(folder / file, obj)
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
    state = q.snapshot(stores, head, k, meta, assets, allowed)
    print("SEALED", state["receipt"], out["fit"], entry["panel"], flush=True)


def inspect_a8(name, depth):
    import torch
    from collections import Counter
    from . import a6_state as journal

    require(
        re.fullmatch("a8_[A-Za-z0-9][A-Za-z0-9_-]{0,43}", name) and depth > 0,
        "campaign",
    )
    primary = p.ROOT / "sessions" / name
    backup = Path(os.environ["Z"]) / "alpha06/live" / name
    root = Path(os.environ["B2"]) / "alpha06-sessions" / name
    head = journal.load(primary, backup)
    require(
        head and not head["degraded"] and head["generation"] == depth, "journal head"
    )
    previous = a.bases()["G1"][1]
    prior = 0
    results = []
    for k in range(1, depth + 1):
        path = root / f"round-{k:05}"
        summary = a.c.tr.read(path / "summary.json")
        roster = a.c.tr.read(path / "roster.json")
        ledger = a.c.tr.read(path / "ledger.json")
        trial = pe.campaign(**ledger)["attempts"][-1]
        require(trial == summary["panel"] and len(ledger["attempts"]) == k, "ledger")
        for store in (primary, backup):
            require(
                a.c.tr.read(store / f"registration-{k:05}.json")
                == dict(registration=trial["registration"]),
                "witness",
            )
        fit = summary["fit"]
        require(
            digest(path / "model.pt") == trial["candidate"] == fit["candidate"]
            and fit["parent"] == previous
            and fit["proof"] == 0,
            "model lineage",
        )
        previous = trial["candidate"]
        state = torch.load(path / "resume.pt", weights_only=True, map_location="cpu")
        order = state["order"].tolist()
        require(
            fingerprint(order) == fit["order"]
            and sorted(order) == list(range(fit["natural"]))
            and state["model"] == previous,
            "batch",
        )
        steps = {int(x["step"]) for x in state["optimizer"]["state"].values()}
        prior += len(fit["losses"])
        require(steps == {prior}, "optimizer continuity")
        games = json.loads(gzip.decompress((path / "games.gz").read_bytes()))
        require(
            fingerprint(games) == summary["games"]
            and len(games) == summary["training"] + summary["evaluation"],
            "archives",
        )
        seen = Counter()
        outcomes = Counter()
        raw = []
        for i, g in enumerate(games):
            role = "train" if i < summary["training"] else "eval"
            replay_game(g, roster[role][g["index"]], role)
            seen[g["termination"]] += 1
            if role == "train":
                if g["actors"][1] == "sf":
                    outcomes[str(g["seat"] * g["winner"])] += 1
            else:
                w = ledger["anchors"]
                raw.append(
                    rep.row(
                        g,
                        ledger["protocol"],
                        dict(
                            random=a.RAND,
                            child=previous,
                            G0=w["initial"],
                            G1=w["incumbent"],
                            parent=fit["parent"],
                        ),
                    )
                )
        require(raw == ledger["attempts"][-1]["rows"], "PGN rating mismatch")
        results.append(
            dict(
                summary=summary,
                plies=sum(len(g["moves"]) for g in games),
                terminations=dict(seen),
                stockfish=dict(outcomes),
                optimizer_steps=prior,
                slots=len(state["optimizer"]["state"]),
                resume=digest(path / "resume.pt"),
            )
        )
    return dict(
        results=results,
        receipt=head["receipt"],
        opponent_allowed=head["opponent_allowed"],
        ledger=ledger,
    )


def main():
    import chess
    from quartz.dead import Board

    name = os.environ["A8_RUN"]
    k = int(os.environ["A8_GEN"])
    require(
        re.fullmatch("a8_[A-Za-z0-9][A-Za-z0-9_-]{0,43}", name) and k > 0, "A8 campaign"
    )
    require(
        not any(
            os.environ.get(t)
            for t in (
                "A6_TARGET",
                "A6_WITNESS",
                "A6_POOL_SHA",
                "A6_RECEIPT",
                "A7_CAMPAIGN",
                "A7_WITNESS",
                "A7_SPEC_SHA",
                "A7_RECEIPT",
            )
        ),
        "legacy evidence",
    )
    backup = Path(os.environ["Z"]) / "alpha06/live" / name
    primary = p.ROOT / "sessions" / name
    root = Path(os.environ["B2"]) / "alpha06-sessions" / name
    require(
        Path("/media", Path.home().name, "backup").is_mount()
        and primary.parent.stat().st_dev != Path(os.environ["Z"]).stat().st_dev,
        "backup",
    )
    require(
        shutil.disk_usage(p.ROOT).free > 200_250_000_000
        and shutil.disk_usage(root.parent).free > 20_250_000_000,
        "storage reserve",
    )
    root.mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((root / "lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        for store in (primary, backup):
            store.mkdir(exist_ok=True, parents=True)
            q.put(
                store / "protocol.json",
                dict(
                    engine=digest(binary()),
                    launcher=digest(Path(__file__)),
                    cohort=digest(Path(chess_stockfish.__file__)),
                    recovery=digest(Path(rec.__file__)),
                    rules=digest(Path(__file__).parents[2] / "quartz/dead.py"),
                    sf=digest(Path(os.environ["SF"])),
                ),
            )
        stack.enter_context(patch.object(chess, "Board", Board))
        stack.enter_context(patch.object(a, "binary", binary))
        stack.enter_context(patch.object(q, "put", rec.publish))
        stack.enter_context(patch.object(q, "permit", permit))
        a8_cycle(k, root, (primary, backup), target(os.environ))
        audit = inspect_a8(name, k)
        report = stability.assess(campaign=True, **audit["ledger"])
        folder = root / f"round-{k:05}"
        q.put(folder / "audit.json", audit)
        q.put(folder / "diagnostic.json", report)
        print(
            "VERIFIED",
            audit["receipt"],
            report["attempts"][-1]["stability"],
            flush=True,
        )


if __name__ == "__main__":
    main()
