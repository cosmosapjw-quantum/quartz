"""Supervised A9 cycle: sliding-buffer discounted natural RL + competitive curriculum.

Fixes the A8 sample-starvation (600:1), 0-112 unrestricted Stockfish blowout
bias, and SF1000 cutoff-power starvation (`MIN_CUTOFF_PAIRS = 64`). External
opponents (Stockfish UCI_Elo=1320 and fixed-seed epsilon-diluted rungs) are
strictly black-box move opponents — zero teacher-student distillation.
"""

from __future__ import annotations

from collections import Counter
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

from quartz import chess_stockfish as csf, panel_elo as pe, stability
from . import (
    a6_cycle as q,
    a6_dual as dual,
    a6_play as a,
    a6_proof as p,
    a6_report as rep,
    a7_recovery as rec,
    a8_cycle as c8,
)
from .dev_replay import digest, encode, fingerprint, require

SF_TARGET = 1000
MAX_PLIES_SAFE = 600
REPLAY_WINDOW_ROUNDS = 4
TRAIN_EPOCHS = 3
TRAIN_LR = 1e-4
TRAIN_WEIGHT_DECAY = 1e-4
MC_GAMMA = 0.985
CURRICULUM_EPS = 0.55


def _pin_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha9-20270102/engine_pin.json"


def binary() -> Path:
    exe = Path(os.environ["B2"]) / "a9/release/mcts_demo"
    require(exe.is_file(), f"missing A9 binary: {exe}")
    pin_file = _pin_path()
    if pin_file.is_file():
        expected = json.loads(pin_file.read_text(encoding="utf-8"))["sha256"]
        require(digest(exe) == expected, "A9 engine SHA changed")
    return exe


def permit(prior, model, excluded, seal):
    """Retire external opponent games only once >= MIN_CUTOFF_PAIRS crosses sf_1000."""
    require(type(prior) is bool, "cutoff")
    if not prior or seal is None:
        return prior
    campaign, witness, spec, receipt = seal
    report = csf.audit(
        campaign,
        witness,
        candidate=model,
        spec=spec,
        receipt=receipt,
        excluded=excluded,
        require_cutoff_power=True,
    )
    require(
        report["spec"]["target"] == SF_TARGET
        and report["spec"]["stockfish_sha256"] == digest(Path(os.environ["SF"])),
        "stockfish anchor mismatch",
    )
    return not report["sf_1000"]


def target(env):
    keys = ("A9_SF_CAMPAIGN", "A9_SF_WITNESS", "A9_SF_SPEC_SHA", "A9_SF_RECEIPT")
    if not any(k in env for k in keys):
        return None
    require(all(env.get(k) for k in keys), "partial stockfish target")
    return (
        csf._read(Path(env[keys[0]])),
        csf._read(Path(env[keys[1]])),
        env[keys[2]],
        env[keys[3]],
    )


def _open_curriculum_sf(stack: ExitStack, enabled: bool):
    import chess.engine

    if not enabled:
        return None
    sf = chess.engine.SimpleEngine.popen_uci(Path(os.environ["SF"]))
    stack.callback(sf.quit)
    sf.configure(
        dict(
            Threads=1,
            Hash=16,
            UCI_LimitStrength=True,
            UCI_Elo=csf.UCI_ELO_MIN,
        )
    )
    return sf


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
    diluted_eps=None,
):
    """Run one chess game with A9 game-agnostic search facts and optional diluted SF."""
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
    diluted = (
        csf.DilutedStockfishOpponent(
            sf,
            eps=float(diluted_eps),
            seed=9300000 + i * 31,
            move_time_s=0.008,
        )
        if sf is not None and diluted_eps is not None
        else None
    )
    while True:
        state = enc.read("chess", ids)
        z = a.c.outcome(b, state)
        if z is not None or len(ids) >= max_plies:
            break
        side = 1 if b.turn else -1
        require(state["player"] == side, "side")
        who = actors[0 if side == seat else 1]
        seed = 9300000 + i * 4096 + len(ids) + (1024 if seat < 0 else 0)
        table = rules.read("chess", moves)
        a.c.legal(b, table, state["legal"])
        pi = None
        sims = blocks = 0
        fact = None
        if who in ("sf", "sf_dil", "random"):
            before = monotonic_ns()
            if who == "sf":
                require(sf is not None, "opponent forbidden")
                lim = sf_limit or chess.engine.Limit(time=0.008)
                mv = sf.play(b, lim, game=gid).move.uci()
            elif who == "sf_dil":
                require(diluted is not None, "diluted opponent unavailable")
                mv = diluted.play(b, opening_hash=op["opening_hash"], seat=seat, game_id=gid)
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


def rows_for_a9(g, op, enc, learn, *, gamma: float = MC_GAMMA):
    """Extract pure natural training rows with discounted terminal MC target."""
    import chess

    ids = list(op["indices"])
    board = chess.Board()
    for move in op["moves"]:
        board.push_uci(move)
    end_ply = max(len(g["moves"]) - 1, 0)
    items = []
    for t in g["turns"]:
        require(
            t["side"] == (1 if board.turn else -1)
            and t["actor"] == g["actors"][int(t["side"] != g["seat"])],
            "actor",
        )
        if t["actor"] in ("G1", "clone") and t["sims"] > 0:
            row = enc.read("chess", ids)
            ply_now = len(ids)
            require(
                t["orbit"] == learn.symmetry_orbit_key_v174("chess", row)[2]
                and row["player"] == t["side"]
                and t["idx"] in row["legal"]
                and all(k in row["legal"] and 0 <= v <= 1 for k, v in t["pi"])
                and abs(sum(q for _, q in t["pi"]) - 1) < 1e-5,
                "target",
            )
            dist = max(0, end_ply - ply_now)
            discounted_z = float((gamma ** dist) * (g["winner"] * t["side"]))
            items.append(
                dict(
                    row,
                    lane="chess",
                    ply=ply_now,
                    finished=True,
                    visit_probs=t["pi"],
                    terminal_z=discounted_z,
                    raw_terminal_z=float(g["winner"] * t["side"]),
                    orbit=t["orbit"],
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


def _train_jobs(ops, external: bool):
    """Balanced 50% self-play + 50% competitive curriculum (sf_dil or sf_1320)."""
    out = []
    for i, op in enumerate(ops):
        for side in (1, -1):
            out.append((i, op, side, ("G1", "clone")))
        if external:
            for side in (1, -1):
                opp = "sf_dil" if (i % 2 == 0) else "sf"
                out.append((i, op, side, ("G1", opp)))
    return out


def play_batch(directory, role, ops, assets, external, enc, rules, learn):
    directory.mkdir(exist_ok=True)
    files = {k: digest(v) for k, v in assets.items()}
    setup = {k: (path, files[k]) for k, path in assets.items()}
    transcript = []
    with ExitStack() as st:
        services, obs = a.setup(st, enc, setup)
        sf = _open_curriculum_sf(st, role == "train" and external)
        schedule = (
            _train_jobs(ops, external)
            if role == "train"
            else q.jobs(ops, role, False, "parent" in assets)
        )
        for j, (i, op, side, pair) in enumerate(schedule):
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
                    "a9-curriculum-v1",
                    digest(Path(__file__)),
                ]
            )
            if not path.exists():
                game = play_game(
                    op,
                    i,
                    side,
                    pair,
                    "virtual",
                    enc,
                    rules,
                    services,
                    files,
                    obs,
                    sf,
                    diluted_eps=(CURRICULUM_EPS if pair[1] == "sf_dil" else None),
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
            c8.replay_game(game, op, role)
            transcript.append(game)
            print(role, j, side, pair, game["winner"], len(game["moves"]), flush=True)
    return transcript


def optimize_sliding(path: Path, pool: list[dict], model: Path, resume: Path | None, k: int, learn):
    """Multi-epoch AdamW optimization on the sliding natural replay buffer."""
    import torch

    require(len(pool) > 0, "empty replay buffer")
    torch.manual_seed(p.SEED + k)
    init = torch.load(model, map_location="cpu", weights_only=True)
    net = learn.ReaderV13().cuda()
    net.load_state_dict(init["model_state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WEIGHT_DECAY)
    if resume:
        old = torch.load(resume, map_location="cpu", weights_only=True)
        require(
            old["model"] == digest(model) and old["generation"] == k - 1,
            "restore model",
        )
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["cpu"])
        torch.cuda.set_rng_state(old["cuda"])
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    losses = []
    orders = []
    for _epoch in range(TRAIN_EPOCHS):
        order = torch.randperm(len(pool), device="cuda")
        orders.append(order.tolist())
        for ids in order.split(learn.BATCH_SZ):
            indices = ids.tolist()
            b = learn.build_batch([pool[i] for i in indices])
            b["policy"] = torch.ones(len(indices), device="cuda")
            from . import a6_dual as dual_mod

            losses.extend(
                dual_mod.train(net, b, torch.arange(len(indices), device="cuda"), opt)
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
            orders=orders,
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
        epochs=TRAIN_EPOCHS,
        lr=TRAIN_LR,
        weight_decay=TRAIN_WEIGHT_DECAY,
        gamma=MC_GAMMA,
        peak=peak,
        time=elapsed,
        order=fingerprint(orders),
        natural=len(pool),
        proof=0,
        proof_test=score,
    )


def _load_prior_replay(run: Path, k: int) -> list[dict]:
    rows = []
    start_round = max(1, k - REPLAY_WINDOW_ROUNDS + 1)
    for r_idx in range(start_round, k):
        rpath = run / f"round-{r_idx:05}" / "new_rows.gz"
        if rpath.is_file():
            rows.extend(json.loads(gzip.decompress(rpath.read_bytes())))
    return rows


def a9_cycle(k: int, run: Path, stores, seal=None):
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
            "a9-sliding-buffer-discounted-curriculum",
            MC_GAMMA,
            TRAIN_EPOCHS,
            TRAIN_LR,
            CURRICULUM_EPS,
            a.RAND,
            *[digest(Path(x.__file__)) for x in [a, c8, dual, journal, pe]],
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
            enc, binary(), ["chess"], f"L04_alpha09_{run.name}_{k}"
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
        new_rows = []
        counts = {}
        win_loss = Counter()
        for g in train:
            subset = rows_for_a9(g, tr[g["index"]], enc, learn, gamma=MC_GAMMA)
            source = g["actors"][1]
            counts[source] = counts.get(source, 0) + len(subset)
            win_loss[f"{source}:{g['seat'] * g['winner']}"] += 1
            new_rows.extend(subset)
        require(new_rows, "no training data")
        (folder / "new_rows.gz").write_bytes(
            gzip.compress(encode(new_rows).encode(), mtime=0)
        )
        prior_rows = _load_prior_replay(run, k)
        replay_pool = prior_rows + new_rows
        paired = json.loads(gzip.decompress(proof.read_bytes()))

        def key(r):
            return learn.symmetry_orbit_key_v174("chess", r)[2]

        proof_orbits = set(map(key, paired["test"]))
        exposed = {t["orbit"] for g in train for t in g["turns"]}
        pool_orbits = {r["orbit"] for r in replay_pool}
        require(not (exposed | pool_orbits).intersection(proof_orbits), "tactical exposure")
        info = optimize_sliding(
            folder,
            replay_pool,
            model,
            head["files"].get("resume.pt"),
            k,
            learn,
        )
        info.update(
            train_seconds=elapsed,
            counts=counts,
            new_rows=len(new_rows),
            replay_rows=len(replay_pool),
            replay_window=REPLAY_WINDOW_ROUNDS,
            win_loss=dict(win_loss),
        )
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
        not (exposed | old | pool_orbits) & (evaluated | prev) and not evaluated & prev,
        "cross-round exposure",
    )
    (folder / "exposure.gz").write_bytes(
        gzip.compress(
            encode([sorted(old | exposed | pool_orbits), sorted(prev | evaluated)]).encode(),
            mtime=0,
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
            "new_rows.gz",
            "ledger.json",
            "summary.json",
            "exposure.gz",
        ]
    }
    meta = dict(
        meta,
        train_ids=meta["train_ids"] + train_ids,
        eval_ids=meta["eval_ids"] + eval_ids,
        replay_ids=meta["replay_ids"] + train_ids,
        attempts=attempts,
        last=rating["receipt"],
    )
    state = q.snapshot(stores, head, k, meta, assets, allowed)
    print("SEALED", state["receipt"], out["fit"], entry["panel"], flush=True)


def main():
    import chess
    from quartz.dead import Board

    name = os.environ["A9_RUN"]
    k = int(os.environ["A9_GEN"])
    require(
        re.fullmatch("a9_[A-Za-z0-9][A-Za-z0-9_-]{0,43}", name) and k > 0, "A9 campaign"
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
        and shutil.disk_usage(root.parent).free > 200_250_000_000,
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
                    cohort=digest(Path(csf.__file__)),
                    recovery=digest(Path(rec.__file__)),
                    rules=digest(Path(__file__).parents[2] / "quartz/dead.py"),
                    sf=digest(Path(os.environ["SF"])),
                ),
            )
        stack.enter_context(patch.object(chess, "Board", Board))
        stack.enter_context(patch.object(a, "binary", binary))
        stack.enter_context(patch.object(q, "put", rec.publish))
        stack.enter_context(patch.object(q, "permit", permit))
        a9_cycle(k, root, (primary, backup), target(os.environ))


if __name__ == "__main__":
    main()
