"""Post-hoc resumption of every pending pair with fresh caches and full history."""

from contextlib import ExitStack, closing
import json
from pathlib import Path
from . import (
    a5_fixed as f,
    a5_chess as c,
    a5_train as t,
    a5_value as v,
    dev_replay as d,
)
from .dev_replay import digest, require, fingerprint

ROOT = v.ROOT / "resume"


def resume(g, op, services, enc, rules, weights):
    import chess

    require(g["winner"] is None and len(g["moves"]) == 300, "pending only")
    moves = list(g["moves"])
    ids = list(op["indices"]) + [r["idx"] for r in g["turns"]]
    board = chess.Board()
    for uci in moves:
        board.push_uci(uci)
    require(
        len(ids) == 300 and c.outcome(board, enc.read("chess", ids)) is None, "prefix"
    )
    for srv in services.values():
        require(
            srv[0].send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "clear",
        )
    suffix = []
    while len(moves) < 1024:
        table = rules.read("chess", moves)
        state = enc.read("chess", ids)
        c.legal(board, table, state["legal"])
        side = 1 if board.turn else -1
        actor = "new" if g["seat"] == side else "base"
        seed = 8640000 + g["index"] * 1000 + len(moves)
        req = d.request("chess", moves, d.A, seed, True, "virtual")
        req["virtual_clock_blocks"] = 4
        got = c.arena.c.c.play.send(services[actor], req)
        r = got["response"]
        action, mv = r["chosen_idx"], r["move_str"]
        require(
            r["clock"] == "virtual"
            and r["evaluator_sha256"] == weights[actor]
            and 0 <= r["blocks"] <= 4
            and table[action] == mv
            and state["player"] == side,
            "identity or legality",
        )
        suffix.append(
            dict(
                actor=actor,
                side=side,
                idx=action,
                move=mv,
                weight=weights[actor],
                sims=r["sims_total"],
                blocks=r["blocks"],
                ns=got["e2e_ns"],
                seed=seed,
            )
        )
        moves.append(mv)
        ids.append(action)
        board.push_uci(mv)
        y = c.outcome(board, enc.read("chess", ids))
        if y is not None:
            return dict(
                g,
                moves=moves,
                turns=g["turns"] + suffix,
                winner=y,
                reason=board.outcome().termination.name,
            )
    return dict(g, moves=moves, turns=g["turns"] + suffix, reason="unresolved")


def main():
    import torch
    from . import dev_learning as learn

    t.configure()
    torch.set_num_threads(1)
    contract = t.read(f.DST / "plan.json")
    primary = t.read(f.DST / "FIXED.json")
    original = primary["protocol"]
    paths = {
        "base": c.arena.paths()["TR"],
        "new": (c.ROOT / "pilot/gen1.pt", primary["model"]["new"]),
    }
    require(
        fingerprint(contract) == original
        and all(
            digest(p) == h == primary["model"][name] for name, (p, h) in paths.items()
        ),
        "frozen",
    )
    ops = contract["openings"]
    games = [
        f.load(f.DST / f"{i}-{s}.gz", original, op["opening_hash"], s)
        for i, op, s in f.schedule(ops)
    ]
    require(fingerprint(games) == primary["roster"], "resume all")
    protocol = fingerprint(
        [original, digest(Path(__file__)), "fresh-cache-continuation"]
    )
    pending = []
    ROOT.mkdir(exist_ok=True)
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        c.LegalProbe(d.BIN) as rules,
        ExitStack() as st,
    ):
        services, obs, _ = c.arena.setup(st, "chess", enc, paths, True)
        require(obs == contract["observer"], "observer")
        for j, g in enumerate(games):
            if g["winner"] is not None:
                continue
            path = ROOT / f"{j}.gz"
            if not path.exists():
                ext = resume(g, ops[g["index"]], services, enc, rules, primary["model"])
                f.store(path, dict(game=ext, hash=fingerprint(ext), protocol=protocol))
            x = f.load(path, protocol, g["opening"], g["seat"])
            require(
                x["turns"][: len(g["turns"])] == g["turns"]
                and x["moves"][:300] == g["moves"],
                "changed prefix",
            )
            games[j] = x
            pending.append(
                dict(
                    index=x["index"],
                    seat=x["seat"],
                    winner=x["winner"],
                    reason=x["reason"],
                    plies=len(x["moves"]),
                    prefix=fingerprint(g),
                    extended=fingerprint(x),
                )
            )
            print(pending[-1], flush=True)
    out = dict(
        **d.DEV,
        protocol=protocol,
        primary=original,
        extension=pending,
        **f.estimate(games, protocol, primary["model"]),
    )
    (ROOT / "RESUME.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
