"""Resumable fixed-work chess diagnostic. Never pool this with clock games."""

from contextlib import closing, ExitStack
import gzip
import json
from pathlib import Path
import os
from . import a5_chess as c, a5_train as t, a5_value as v, dev_replay as d
from .dev_replay import require, digest, fingerprint

DST = v.ROOT / "fixed"
STAGE = "L04_dev_alpha05_fixed_chess_0"


def schedule(ops):
    for i, o in enumerate(ops):
        for seat in (1, -1) if i % 2 == 0 else (-1, 1):
            yield i, o, seat


def single(op, index, seat, enc, rules, services, weights):
    import chess

    board = chess.Board()
    ids = list(op["indices"])
    moves = list(op["moves"])
    for mv in moves:
        board.push_uci(mv)
    turns = []
    for srv in services.values():
        require(
            srv[0].send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "reset",
        )
    while True:
        state = enc.read("chess", ids)
        z = c.outcome(board, state)
        if z is not None or len(ids) >= 300:
            break
        table = rules.read("chess", moves)
        c.legal(board, table, state["legal"])
        side = 1 if board.turn else -1
        name = "new" if side == seat else "base"
        seed = 8640000 + 1000 * index + len(ids)
        req = d.request("chess", moves, d.A, seed, True, "virtual")
        req["virtual_clock_blocks"] = 4
        got = c.arena.c.c.play.send(services[name], req)
        r = got["response"]
        idx = r["chosen_idx"]
        mv = r["move_str"]
        require(
            r["clock"] == "virtual"
            and 0 <= r["blocks"] <= 4
            and table[idx] == mv
            and state["player"] == side
            and r["evaluator_sha256"] == weights[name],
            "clock or weights",
        )
        turns.append(
            dict(
                actor=name,
                side=side,
                idx=idx,
                move=mv,
                weight=weights[name],
                sims=r["sims_total"],
                blocks=r["blocks"],
                seed=seed,
                ns=got["e2e_ns"],
            )
        )
        board.push_uci(mv)
        moves.append(mv)
        ids.append(idx)
    return dict(
        section="fixed",
        index=index,
        seat=seat,
        opening=op["opening_hash"],
        moves=moves,
        turns=turns,
        winner=z,
    )


def store(path, record):
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        f.write(gzip.compress(d.encode(record).encode(), mtime=0))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(path, protocol, opening, seat):
    with gzip.open(path, "rt") as f:
        obj = json.load(f)
    g = obj["game"]
    require(
        obj["protocol"] == protocol
        and g["opening"] == opening
        and g["seat"] == seat
        and obj["hash"] == fingerprint(g),
        "resume identity",
    )
    return g


def estimate(games, protocol, weights):
    rows = []
    for i in range(0, len(games), 2):
        a, b = games[i : i + 2]
        require(
            a["opening"] == b["opening"]
            and a["seat"] == -b["seat"]
            and a["seat"] in (-1, 1),
            "incomplete pair",
        )
        if a["winner"] is None or b["winner"] is None:
            continue
        for g in (a, b):
            new, old = weights["new"], weights["base"]
            rows.append(
                dict(
                    game="chess",
                    protocol=protocol,
                    opening=g["opening"],
                    first=new if g["seat"] == 1 else old,
                    second=old if g["seat"] == 1 else new,
                    score_first=(1 + g["winner"]) / 2,
                )
            )
    w, draw, loss, cap = c.tally(games)
    lo = (w + 0.5 * draw) / len(games)
    diag = (
        c.elo.rate(
            rows,
            game="chess",
            protocol=protocol,
            anchor=weights["base"],
            candidate=weights["new"],
        )
        if rows
        else None
    )
    return dict(
        wdlc=[w, draw, loss, cap],
        all_scores=[lo, lo + cap / len(games)],
        complete_only=diag,
        void=bool(cap),
        crossed=False,
    )


def main():
    import torch
    from . import dev_learning as learn

    t.configure()
    torch.set_num_threads(1)
    DST.mkdir(exist_ok=True)
    rep = t.read(v.DOC / "PILOT.json")
    paths = dict(
        base=c.arena.paths()["TR"], new=(c.ROOT / "pilot/gen1.pt", rep["fit"]["child"])
    )
    weights = {k: digest(p) for k, (p, h) in paths.items()}
    require(weights == rep["records"]["eval"]["weights"], "weights")
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        c.LegalProbe(d.BIN) as rules,
        ExitStack() as st,
    ):
        bank = learn.opening_pools(enc, d.BIN, ["chess"], STAGE)
        ops = bank["eval"]["chess"] + bank["train"]["chess"]
        used = {x["opening_hash"] for x in t.read(c.arena.OPS)["chess"]} | set(
            t.read(v.BASE / "blocked.json")["chess"]
        )
        require(len({x["opening_hash"] for x in ops} - used) == 32, "openings")
        srv, obs, _ = c.arena.setup(st, "chess", enc, paths, True)
        contract = dict(
            source=digest(Path(__file__)),
            pilot=digest(v.DOC / "PILOT.json"),
            observer=obs,
            openings=ops,
            weights=weights,
            native=c.arena.c.base.NATIVE,
            rules=d.BINARY,
            blocks=4,
            seed=8640000,
        )
        protocol = fingerprint(contract)
        plan = DST / "plan.json"
        if plan.exists():
            require(t.read(plan) == contract, "resume")
        else:
            plan.write_text(d.encode(contract))
        games = []
        for i, op, seat in schedule(ops):
            path = DST / f"{i}-{seat}.gz"
            if not path.exists():
                g = single(op, i, seat, enc, rules, srv, weights)
                store(path, dict(game=g, hash=fingerprint(g), protocol=protocol))
            g = load(path, protocol, op["opening_hash"], seat)
            games.append(g)
            print(i, seat, g["winner"], len(g["turns"]), flush=True)
    result = dict(
        **d.DEV,
        protocol=protocol,
        model=weights,
        roster=fingerprint(games),
        turns=sum(len(g["turns"]) for g in games),
        **estimate(games, protocol, weights),
    )
    (DST / "FIXED.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
