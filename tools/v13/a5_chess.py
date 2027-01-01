"""Bounded development pilot. No external eval labels, no campaign or automatic promotion."""

from collections import Counter
from contextlib import ExitStack, closing
import gzip
import json
import os
from pathlib import Path
from time import monotonic_ns
from . import (
    a5_value as v,
    a5_train as tr,
    a5_review as arena,
    a5_elo as elo,
    dev_replay as d,
)
from .a4_fault import LegalProbe
from .dev_replay import require, digest, fingerprint

ROOT = v.ROOT / "chess"
SF = "00628bd9c9855c1b7ff93d7f8d51b413586cdc6336fe637f9a14a61531a05aca"
SECTIONS = {"opponent": range(3, 7), "self": range(7, 11), "eval": range(11, 19)}


def legal(board, table, ids):
    require(
        set(table) == set(ids)
        and len(table) == len(ids)
        and len(set(table.values())) == len(table)
        and set(table.values()) == {m.uci() for m in board.legal_moves},
        "chess legal sets",
    )


def outcome(board, state):
    result = board.outcome(claim_draw=False)
    require((result is not None) == state["finished"], "terminal disagreement")
    if result is None:
        return None
    winner = 0 if result.winner is None else 1 if result.winner else -1
    require(winner == state["outcome_p1"], "winner mismatch")
    return winner


def play(op, section, index, seat, services, enc, rules, sf, ids):
    import chess
    import chess.engine

    board = chess.Board()
    moves = list(op["moves"])
    indices = list(op["indices"])
    for mv in moves:
        board.push_uci(mv)
    for srv in services.values():
        require(
            srv[0].send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "clear",
        )
    turns = []
    game_id = object()
    while True:
        state = enc.read("chess", indices)
        z = outcome(board, state)
        if z is not None or len(moves) >= 300:
            break
        lookup = rules.read("chess", moves)
        legal(board, lookup, state["legal"])
        side = 1 if board.turn else -1
        require(side == state["player"], "side")
        actor = (
            ("new" if section == "eval" else "base")
            if side == seat
            else {"eval": "base", "opponent": "sf", "self": "clone"}[section]
        )
        seed = (
            8590000
            + index * 2000
            + len(moves)
            + (1000 if section == "self" and seat == -1 else 0)
        )
        if actor == "sf":
            t = monotonic_ns()
            answer = sf.play(board, chess.engine.Limit(time=0.008), game=game_id)
            elapsed = monotonic_ns() - t
            move = answer.move.uci()
            idx = {s: a for a, s in lookup.items()}[move]
            prob = None
            sims = 0
        else:
            req = arena.c.c.play.request("chess", moves, seed, "raw")
            got = arena.c.c.play.send(services[actor], req)
            r = got["response"]
            idx, move = r["chosen_idx"], r["move_str"]
            elapsed = got["e2e_ns"]
            prob = r["visit_probs"]
            sims = r["sims_total"]
            require(
                r["evaluator_sha256"] == ids[actor]
                and r["budget_us"] == 8000
                and lookup[idx] == move,
                "identity",
            )
        turns.append(
            dict(
                actor=actor,
                side=side,
                idx=idx,
                move=move,
                ns=elapsed,
                seed=seed,
                pi=prob,
                sims=sims,
                weight=SF if actor == "sf" else r["evaluator_sha256"],
            )
        )
        indices.append(idx)
        moves.append(move)
        board.push_uci(move)
    return dict(
        section=section,
        index=index,
        seat=seat,
        opening=op["opening_hash"],
        moves=moves,
        winner=z,
        turns=turns,
    )


def label(turn, winner):
    if winner is None or turn["actor"] == "sf" or turn["sims"] == 0:
        return None
    require(
        turn["actor"] in ("base", "clone")
        and turn["side"] in (1, -1)
        and type(winner) is int
        and winner in (-1, 0, 1)
        and turn["sims"] > 0,
        "train actor",
    )
    return turn["side"] * winner


def gather(games, enc, ops, learn):
    rows = []
    seen = set()
    counts = Counter()
    for g in games:
        require(
            g["section"] in ("opponent", "self")
            and g["index"] in SECTIONS[g["section"]],
            "training partition",
        )
        history = list(ops[g["index"]]["indices"])
        for t in g["turns"]:
            y = label(t, g["winner"])
            if y is not None:
                r = enc.read("chess", history)
                require(
                    t["side"] == r["player"]
                    and t["idx"] in r["legal"]
                    and t["pi"]
                    and len(dict(t["pi"])) == len(t["pi"])
                    and all(a in r["legal"] and 0 <= p <= 1 for a, p in t["pi"])
                    and abs(sum(p for _, p in t["pi"]) - 1) < 1e-5,
                    "quartz training row",
                )
                rows.append(
                    dict(
                        r,
                        lane="chess",
                        ply=len(history),
                        terminal_z=y,
                        finished=True,
                        visit_probs=t["pi"],
                    )
                )
                seen.add(learn.symmetry_orbit_key_v174("chess", r)[2])
                counts[(g["section"], y)] += 1
            history.append(t["idx"])
    require(
        rows
        and not seen.intersection(ops[i]["opening_hash"] for i in SECTIONS["eval"]),
        "empty or leaked opening",
    )
    return rows, seen, {str(k): n for k, n in counts.items()}


def update(path, rows, learn, out):
    import torch
    from .l02_architectures import take

    init = torch.load(path, map_location="cpu", weights_only=True)
    torch.manual_seed(4109201)
    net = learn.ReaderV13()
    net.load_state_dict(init["model_state_dict"], strict=True)
    net.train().cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=learn.LR)
    batch = learn.build_batch(rows)
    order = torch.randperm(len(rows), device="cuda")
    losses = []
    for indices in order.split(learn.BATCH_SZ):
        b = take(batch, indices)
        logits, values, *_ = net(b)
        loss = (
            -(b["pi"] * logits.log_softmax(1)).sum(1) + (values - b["z"]).square()
        ).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        losses.append(loss.item())
    require(
        any(
            not torch.equal(y.cpu(), init["model_state_dict"][x])
            for x, y in net.state_dict().items()
        ),
        "no parameter update",
    )
    torch.save(dict(model_state_dict=net.state_dict(), cfg=init["cfg"]), out)
    return dict(
        steps=len(losses),
        order=fingerprint(order.tolist()),
        losses=losses,
        rows=len(rows),
        inputs=fingerprint(rows),
        child=digest(out),
        parent=digest(path),
    )


def schedule(section):
    for i in SECTIONS[section]:
        for seat in (1, -1) if i % 2 else (-1, 1):
            yield i, seat


def tally(games):
    counts = Counter()
    for g in games:
        z = g["winner"]
        counts["C" if z is None else {1: "W", 0: "D", -1: "L"}[g["seat"] * z]] += 1
    return [counts[k] for k in "WDLC"]


def rating(games, protocol, anchor, candidate, overlap=0):
    ops = tr.read(arena.OPS)["chess"]
    require(overlap == 0, "training overlap")
    require(
        len(games) == 16
        and [(g["index"], g["seat"]) for g in games] == list(schedule("eval"))
        and all(
            g["section"] == "eval"
            and g["opening"] == ops[g["index"]]["opening_hash"]
            and (
                g["winner"] is None
                or (type(g["winner"]) is int and g["winner"] in [-1, 0, 1])
            )
            for g in games
        ),
        "eval roster",
    )
    if any(g["winner"] is None for g in games):
        return {"void": True, "crossed": False}
    rows = [
        dict(
            game="chess",
            protocol=protocol,
            opening=g["opening"],
            first=candidate if g["seat"] == 1 else anchor,
            second=anchor if g["seat"] == 1 else candidate,
            score_first=(1 + g["winner"]) / 2,
        )
        for g in games
    ]
    return elo.rate(
        rows, game="chess", protocol=protocol, anchor=anchor, candidate=candidate
    )


def main():
    import chess.engine
    import torch
    from . import dev_learning as learn

    sf_path = Path(os.environ["SF"])
    require(digest(sf_path) == SF and chess.__version__ == "1.11.2", "pilot engine")
    tr.configure()
    torch.set_num_threads(1)
    base = arena.paths()["TR"]
    ops = tr.read(arena.OPS)["chess"]
    require(
        fingerprint(tr.read(arena.OPS)) == tr.read(v.DOC / "VALUE.json")["openings"],
        "bound panel",
    )
    dst = ROOT / "pilot"
    dst.mkdir()
    all_games = []
    records = {}
    fit = None
    with closing(learn.PlanesEncoder(d.BIN)) as enc, LegalProbe(d.BIN) as rules:
        for section in SECTIONS:
            files = {"base": base}
            if section == "self":
                files["clone"] = base
            if section == "eval":
                files["new"] = (dst / "gen1.pt", fit["child"])
            ids = {k: h for k, (_, h) in files.items()}
            with ExitStack() as st:
                srv, obs, _ = arena.setup(st, "chess", enc, files, True)
                sf = None
                if section == "opponent":
                    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
                    st.callback(sf.quit)
                    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": False})
                cohort = []
                for i, side in schedule(section):
                    g = play(ops[i], section, i, side, srv, enc, rules, sf, ids)
                    cohort.append(g)
                    with gzip.open(dst / f"{section}-{i}-{side}.gz", "xt") as stream:
                        stream.write(d.encode(g))
                    print(section, i, side, g["winner"], len(g["turns"]), flush=True)
            del srv
            records[section] = dict(
                wdlc=tally(cohort),
                weights=ids,
                observer=obs,
                games=fingerprint(cohort),
                turns=sum(len(g["turns"]) for g in cohort),
                late=sum(
                    t["ns"] > 8000000
                    for g in cohort
                    for t in g["turns"]
                    if t["actor"] != "sf"
                ),
                sf_late=sum(
                    t["ns"] > 8000000
                    for g in cohort
                    for t in g["turns"]
                    if t["actor"] == "sf"
                ),
            )
            if section != "eval":
                all_games += cohort
            if section == "self":
                rows, seen, mix = gather(all_games, enc, ops, learn)
                fit = update(base[0], rows, learn, dst / "gen1.pt")
                fit["target_mix"] = mix
                (dst / "fit.json").write_text(d.encode(fit))
                del rows
            if section == "eval":
                overlap = 0
                for g in cohort:
                    history = list(ops[g["index"]]["indices"])
                    for t in g["turns"]:
                        overlap += int(
                            learn.symmetry_orbit_key_v174(
                                "chess", enc.read("chess", history)
                            )[2]
                            in seen
                        )
                        history.append(t["idx"])
    protocol = fingerprint([digest(Path(__file__)), obs, cfg_hash(), digest(arena.OPS)])
    report = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        stockfish=SF,
        reference=base[1],
        protocol=protocol,
        fit=fit,
        records=records,
        overlap=overlap,
        rating=rating(cohort, protocol, base[1], fit["child"], overlap)
        if not overlap
        else dict(void=True, crossed=False, reason="overlap"),
    )
    (dst / "PILOT.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )


def cfg_hash():
    return digest(v.DOC / "PROTOCOL.md")


if __name__ == "__main__":
    main()
