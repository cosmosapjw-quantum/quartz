"""Validate all neural training and evaluation moves, UCI, labels and costs."""

from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
from . import (
    a5_chess as c,
    a5_fixed as f,
    a5_train as t,
    dev_replay as d,
)
from .dev_replay import require, digest, fingerprint


def validate(g, op, ids, enc, learn, trained, counts):
    import chess

    board = chess.Board()
    history = list(op["indices"])
    moves = list(op["moves"])
    for u in moves:
        board.push_uci(u)
    section = g["section"]
    require(
        op["opening_hash"] == g["opening"]
        and learn.symmetry_orbit_key_v174("chess", enc.read("chess", history))[2]
        == g["opening"],
        "opening",
    )
    for row in g["turns"]:
        state = enc.read("chess", history)
        side = 1 if board.turn else -1
        name = (
            ("new" if section in ("eval", "fixed") else "base")
            if side == g["seat"]
            else {"fixed": "base", "eval": "base", "self": "clone", "opponent": "sf"}[
                section
            ]
        )
        require(
            not state["finished"]
            and not board.is_game_over()
            and row["ns"] > 0
            and row["actor"] == name
            and state["player"] == row["side"] == side
            and row["idx"] in state["legal"]
            and row["weight"] == (c.SF if name == "sf" else ids[name]),
            "record",
        )
        if section in ("eval", "fixed"):
            counts["training_overlap"] += int(
                learn.symmetry_orbit_key_v174("chess", state)[2] in trained
            )
        if name == "sf":
            require(row["pi"] is None and row["sims"] == 0, "Stockfish label")
            counts["sf"] += 1
        else:
            counts["quartz"] += 1
            counts["zero_work"] += int(row["sims"] == 0)
            counts["ns"] += row["ns"]
            if section == "fixed":
                require(
                    0 <= row["blocks"] <= 4
                    and row["seed"] == 8640000 + 1000 * g["index"] + len(history),
                    "fixed",
                )
            else:
                counts["late"] += int(row["ns"] > 8000000)
                counts["trained"] += int(
                    section != "eval" and row["sims"] > 0 and g["winner"] is not None
                )
        board.push_uci(row["move"])
        moves.append(row["move"])
        history.append(row["idx"])
    state = enc.read("chess", history)
    winner = c.outcome(board, state)
    require(
        winner == g["winner"]
        and (winner is not None or len(history) == 300)
        and moves == g["moves"],
        "terminal",
    )
    counts["cap" if winner is None else board.outcome().termination.name] += 1


def main():
    from . import dev_learning as learn

    dst = c.ROOT / "pilot"
    ops = t.read(c.arena.OPS)["chess"]
    rep = t.read(dst / "PILOT.json")
    require(
        digest(Path(c.__file__)) == rep["source"]
        and digest(dst / "gen1.pt") == rep["fit"]["child"]
        and c.arena.paths()["TR"][1] == rep["reference"],
        "model",
    )
    check = {}
    data = {}
    for section in c.SECTIONS:
        games = []
        for i, s in c.schedule(section):
            with gzip.open(dst / f"{section}-{i}-{s}.gz", "rt") as stream:
                g = json.load(stream)
            require((g["section"], g["index"], g["seat"]) == (section, i, s), "order")
            games.append(g)
        require(
            fingerprint(games) == rep["records"][section]["games"]
            and c.tally(games) == rep["records"][section]["wdlc"],
            "ledger",
        )
        data[section] = games
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        rows, seen, mix = c.gather(data["opponent"] + data["self"], enc, ops, learn)
        require(
            fingerprint(rows) == rep["fit"]["inputs"]
            and mix == rep["fit"]["target_mix"],
            "mask replay",
        )
        for sec, gs in data.items():
            check[sec] = Counter()
            for g in gs:
                validate(
                    g,
                    ops[g["index"]],
                    rep["records"][sec]["weights"],
                    enc,
                    learn,
                    seen,
                    check[sec],
                )
        require(
            check["opponent"]["trained"] + check["self"]["trained"] == len(rows)
            and not check["eval"]["training_overlap"],
            "training separation",
        )
        require(
            c.rating(
                data["eval"], rep["protocol"], rep["reference"], rep["fit"]["child"]
            )
            == rep["rating"],
            "elo",
        )
        contract = t.read(f.DST / "plan.json")
        panel = t.read(f.DST / "FIXED.json")
        require(
            contract["source"] == digest(Path(f.__file__))
            and fingerprint(contract) == panel["protocol"]
            and contract["pilot"] == digest(dst / "PILOT.json")
            and contract["weights"] == rep["records"]["eval"]["weights"],
            "contract",
        )
        games = []
        check["fixed"] = Counter()
        for i, op, s in f.schedule(contract["openings"]):
            game = f.load(
                f.DST / f"{i}-{s}.gz", panel["protocol"], op["opening_hash"], s
            )
            require(game["index"] == i and game["section"] == "fixed", "index")
            validate(game, op, contract["weights"], enc, learn, seen, check["fixed"])
            games.append(game)
        require(
            fingerprint(games) == panel["roster"]
            and all(
                panel[k] == x
                for k, x in f.estimate(
                    games, panel["protocol"], contract["weights"]
                ).items()
            ),
            "rating",
        )
    result = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        counts=check,
        pilot=digest(dst / "PILOT.json"),
        fixed=digest(f.DST / "FIXED.json"),
    )
    (f.DST / "REPLAY.json").write_text(json.dumps(result, indent=1) + "\n")
    print(check)


if __name__ == "__main__":
    main()
