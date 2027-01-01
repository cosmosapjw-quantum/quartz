"""Reconstruct the original ledger from legal full games and audit exposure."""

import json
import gzip
import io
from collections import defaultdict, Counter
from pathlib import Path
from quartz import evaluate_panel
from . import a6_fit as f, a6_play as a, a6_proof as p, a5_elo as e
from .dev_replay import fingerprint, require, digest


def row(g, protocol, weights):
    cand, opp = [weights[k] for k in g["actors"]]
    return dict(
        game="chess",
        protocol=protocol,
        opening=fingerprint(g["moves"][:8]),
        first=cand if g["seat"] == 1 else opp,
        second=opp if g["seat"] == 1 else cand,
        score_first=(1 + g["winner"]) / 2,
    )


def replay(g, op, mode):
    import chess
    import chess.pgn

    b = chess.Board()
    require(g["moves"] == op["moves"] + [t["move"] for t in g["turns"]], "full game")
    for m in op["moves"]:
        b.push_uci(m)
    for t in g["turns"]:
        require(
            not b.is_game_over()
            and t["side"] == (1 if b.turn else -1)
            and t["position"] == fingerprint(b.epd())
            and t["actor"] == g["actors"][int(t["side"] != g["seat"])],
            "replay",
        )
        b.push_uci(t["move"])
    result = {0: "1/2-1/2", 1: "1-0", -1: "0-1"}[g["winner"]]
    require(
        b.result() == result and b.outcome().termination.name == g["termination"],
        "outcome",
    )
    z = chess.pgn.Game.from_board(b)
    x, y = g["actors"][:: g["seat"]]
    z.headers.update(
        White=x,
        Black=y,
        Round=str(1 + g["index"]),
        Event=f"Quartz A6 {mode} {g['clock']}",
        Date="2027.01.01",
    )
    s = str(z) + "\n\n"
    u = chess.pgn.read_game(io.StringIO(s))
    require(
        not u.errors
        and u.headers["Result"] == result
        and [m.uci() for m in u.mainline_moves()] == g["moves"],
        "PGN",
    )
    return s


def stats(games):
    data = Counter({k: 0 for k in "WDL"})
    reasons = Counter()
    seats = Counter()
    turns = defaultdict(list)
    for g in games:
        tag = {1: "W", 0: "D", -1: "L"}[g["winner"] * g["seat"]]
        data[tag] += 1
        reasons[g["termination"]] += 1
        seats[("white/" if g["seat"] > 0 else "black/") + tag] += 1
        for t in g["turns"]:
            turns[t["actor"]].append(t)
    return dict(
        **data,
        score=(data["W"] + data["D"] / 2) / len(games),
        games=len(games),
        end=reasons,
        seats=seats,
        plies=sum(len(g["moves"]) for g in games),
        time={
            k: dict(
                n=len(ts),
                seconds=sum(t["ns"] for t in ts) * 1e-9,
                over8=sum(t["ns"] > 8000000 for t in ts),
                zero=sum(t["sims"] == 0 for t in ts),
                blocks=sum(t["blocks"] for t in ts),
            )
            for k, ts in turns.items()
        },
    )


def main():
    groups = defaultdict(list)
    config = a.c.tr.read(p.ROOT / "arena/plan.json")
    require(
        config["runner"] == digest(Path(a.__file__))
        and config["ops"] == a.c.tr.read(p.ROOT / "mix/plan.json")["ops"],
        "contract",
    )
    seen = set()
    hashes = set()
    for mode in ("mix", "arena"):
        pgn = []
        for op, g in f.games(mode):
            groups["/".join([*g["actors"], g["clock"]])].append(g)
            pgn.append(replay(g, op, mode))
            (seen if mode == "mix" else hashes).update(t["orbit"] for t in g["turns"])
        (p.ROOT / "arena" / (mode + ".pgn")).write_text("".join(pgn).rstrip() + "\n")
    from . import dev_learning as learn

    proofs = f.proof("train") + f.proof("test")
    prior = 0
    with f.closing(learn.PlanesEncoder(a.binary())) as enc:
        for route in ("self", "opponent"):
            for file in (a.c.ROOT / "pilot").glob(route + "-*.gz"):
                with gzip.open(file, "rt") as stream:
                    g = json.load(stream)
                ids = list(a.c.tr.read(a.c.arena.OPS)["chess"][g["index"]]["indices"])
                for t in g["turns"]:
                    seen.add(
                        learn.symmetry_orbit_key_v174("chess", enc.read("chess", ids))[
                            2
                        ]
                    )
                    ids.append(t["idx"])
                    prior += 1
    seen.update(learn.symmetry_orbit_key_v174("chess", x)[2] for x in proofs)
    require(not seen & hashes, "evaluation leak")
    weights = dict(**config["weights"], random=a.RAND)
    protocol = fingerprint(
        [
            config["binary"],
            config["observer"],
            config["protocol"],
            config["runner"],
            "virtual",
            4,
        ]
    )
    ledger = dict(
        game="chess",
        anchors=dict(random=a.RAND, initial=weights["G0"], incumbent=weights["G1"]),
        candidate=weights["M"],
        protocol=protocol,
        rows=[
            row(g, protocol, weights)
            for j in ("random", "G0", "G1")
            for g in groups[f"M/{j}/virtual"]
        ],
    )
    panel = evaluate_panel(**ledger)
    result = {}
    for name, gs in groups.items():
        result[name] = stats(gs)
        if len(gs) == 16:
            c, o, clock = name.split("/")
            h = fingerprint([protocol, clock])
            result[name]["direct"] = e.rate(
                [row(g, h, weights) for g in gs],
                game="chess",
                anchor=weights[o],
                candidate=weights[c],
                protocol=h,
            )
    out = dict(
        panel=panel,
        comparisons=result,
        weights=weights,
        prior=prior,
        seen=len(seen),
        evaluated=len(hashes),
        overlap=0,
        manifest=digest(p.ROOT / "arena/plan.json"),
        ledger=fingerprint(ledger),
    )
    for file, obj in (("LEDGER", ledger), ("ARENA", out)):
        (p.ROOT / "arena" / (file + ".json")).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    print(panel["panel"], flush=True)
    for k, x in result.items():
        print(k, x["score"], x["end"], x["time"])


if __name__ == "__main__":
    main()
