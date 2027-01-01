"""A6 paired runner. Fixed work is primary, wall seconds are measured separately."""

from contextlib import closing, ExitStack
from time import monotonic_ns
from pathlib import Path
import tempfile
import random
import os
from unittest.mock import patch
from . import a5_fixed as f, a5_chess as c, a6_proof as pr, dev_replay as d
from .dev_replay import require, digest, fingerprint, encode

ROOT = pr.ROOT
RAND = fingerprint("uniform legal sorted UCI / python Random(seed) v1")
PAIRS = (("M", "random"), ("M", "G0"), ("M", "G1"), ("M", "S"), ("G1", "G0"))
CLOCK = (("M", "G1"), ("G1", "G0"))


def binary():
    path = Path(os.environ["B2"]) / "alpha06/release/mcts_demo"
    require(
        digest(path) == (ROOT / "rules/final_build.sha256").read_text().split()[0],
        "new binary",
    )
    return path


def bases():
    g1 = c.ROOT / "pilot/gen1.pt"
    require(digest(g1) == c.tr.read(c.v.DOC / "PILOT.json")["fit"]["child"], "prior")
    return dict(G0=c.arena.paths()["TR"], G1=(g1, digest(g1)))


def setup(st, enc, paths):
    # Instantiate both Rust services and the planes encoder from one audited build.
    tmp = Path(st.enter_context(tempfile.TemporaryDirectory()))
    obs = d.ASSETS / "observers/obs_lofgo_no_chess_plastic_ctm.bin"
    osh = d.load_assets()["observers"][obs.name]
    require(
        digest(obs) == osh and all(digest(path) == h for path, h in paths.values()),
        "assets",
    )
    probe = dict(enc.read("chess", []), lane="chess", ply=0)
    with patch.object(c.arena.c.c.play, "native", return_value=binary()):
        return {
            name: c.arena.c.c.service(
                st, "chess", name, probe, tmp, paths, obs, osh, True
            )
            for name in paths
        }, osh


def run(op, i, seat, actors, clock, enc, rules, services, weights, osh, sf=None):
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
    while True:
        state = enc.read("chess", ids)
        z = c.outcome(b, state)
        if z is not None or len(ids) >= 1024:
            break
        side = 1 if b.turn else -1
        require(state["player"] == side, "side")
        who = actors[0 if side == seat else 1]
        seed = 9100000 + i * 4096 + len(ids) + (1024 if seat < 0 else 0)
        table = rules.read("chess", moves)
        c.legal(b, table, state["legal"])
        pi = None
        sims = blocks = 0
        if who in ("sf", "random"):
            before = monotonic_ns()
            if who == "sf":
                require(sf is not None, "opponent forbidden")
                mv = sf.play(b, chess.engine.Limit(time=0.008), game=gid).move.uci()
            else:
                mv = random.Random(seed).choice(sorted(table.values()))
            ns = monotonic_ns() - before
            idx = {v: k for k, v in table.items()}[mv]
        else:
            req = d.request("chess", moves, d.A, seed, True, clock)
            if clock == "virtual":
                req["virtual_clock_blocks"] = 4
            service = services[who]
            result = c.arena.c.c.play.send(service, req)
            ns = result["e2e_ns"]
            r = result["response"]
            idx, mv = r["chosen_idx"], r["move_str"]
            pi, sims, blocks = r["visit_probs"], r["sims_total"], r["blocks"]
            require(
                r["clock"] == clock
                and r["evaluator_sha256"] == weights[who]
                and r["observer_sha256"] == osh
                and r["controller_mode"] == d.A
                and r["budget_us"] == 8000
                and table[idx] == mv
                and (clock != "virtual" or 0 <= blocks <= 4),
                "search contract",
            )
            if sims:
                require(
                    len(pi) == len(dict(pi))
                    and all(a in table and 0 <= p <= 1 for a, p in pi)
                    and abs(sum(p for _, p in pi) - 1) < 1e-5,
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
            )
        )
        moves.append(mv)
        ids.append(idx)
        b.push_uci(mv)
    return dict(
        index=i,
        seat=seat,
        actors=list(actors),
        clock=clock,
        opening=op["opening_hash"],
        winner=z,
        moves=moves,
        turns=turns,
        termination=b.outcome().termination.name if z is not None else None,
    )


def jobs(mode, allowed):
    if mode == "mix":
        for i in range(4):
            for actors in (
                [("G1", "clone"), ("G1", "sf")] if allowed else [("G1", "clone")]
            ):
                for seat in (1, -1) if i % 2 else (-1, 1):
                    yield i, seat, actors, "virtual"
    else:
        require(mode == "arena", "mode")
        for i in range(8):
            for clock, pairs in (
                (("virtual", PAIRS), ("wall", CLOCK))
                if i % 2
                else (("wall", CLOCK), ("virtual", PAIRS))
            ):
                for actors in pairs if i % 2 else pairs[::-1]:
                    for seat in (1, -1) if i % 2 else (-1, 1):
                        yield i, seat, actors, clock


def plan(enc):
    from . import dev_learning as learn

    bank = learn.opening_pools(enc, binary(), ["chess"], "L04_dev_alpha06_chess_0")
    ops = dict(mix=bank["train"]["chess"][:4], arena=bank["eval"]["chess"][:8])
    prior = c.tr.read(c.arena.OPS)["chess"] + c.tr.read(f.DST / "plan.json")["openings"]
    used = {tuple(item["moves"]) for item in prior}
    now = [tuple(op["moves"]) for side in ops.values() for op in side]
    require(len(set(now) - used) == 12, "overlap")
    return ops


def opponent(st, allowed):
    if not allowed:
        return None
    import chess.engine

    path = Path(os.environ["SF"])
    require(digest(path) == c.SF, "opponent changed")
    sf = chess.engine.SimpleEngine.popen_uci(path)
    st.callback(sf.quit)
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": False})
    return sf


def play(mode, allowed):
    import torch
    import chess
    from . import dev_learning as learn

    c.tr.configure()
    torch.set_num_threads(1)
    require(chess.__version__ == "1.11.2", "chess version")
    paths = bases()
    if mode == "mix":
        paths = {"G1": paths["G1"], "clone": paths["G1"]}
    else:
        for key in ("M", "S"):
            path = ROOT / "mix" / (key + ".pt")
            paths[key] = (path, c.tr.read(ROOT / "mix/FIT.json")["arms"][key]["sha"])
    dst = ROOT / mode
    with (
        closing(learn.PlanesEncoder(binary())) as enc,
        c.LegalProbe(binary()) as rules,
        ExitStack() as st,
    ):
        ops = plan(enc)
        started = monotonic_ns()
        srv, osh = setup(st, enc, paths)
        print("setup_ns", monotonic_ns() - started, flush=True)
        weights = {key: h for key, (_, h) in paths.items()}
        contract = dict(
            ops=ops,
            observer=osh,
            weights=weights,
            binary=digest(binary()),
            runner=digest(Path(__file__)),
            protocol=digest(pr.DOC / "PROTOCOL.md"),
            random=RAND,
            stockfish=c.SF if mode == "mix" and allowed else None,
            mode=mode,
        )
        pf = dst / "plan.json"
        if pf.exists():
            require(c.tr.read(pf) == contract, "changed plan")
        else:
            pf.write_text(encode(contract))
        sf = opponent(st, mode == "mix" and allowed)
        tasks = list(jobs(mode, allowed))
        for j, (i, seat, actors, clock) in enumerate(tasks):
            op = ops[mode][i]
            path = dst / f"game{j:03d}.gz"
            h = fingerprint([contract, i, seat, actors, clock])
            if not path.exists():
                g = run(op, i, seat, actors, clock, enc, rules, srv, weights, osh, sf)
                f.store(path, dict(protocol=h, hash=fingerprint(g), game=g))
            g = f.load(path, h, op["opening_hash"], seat)
            print(j, i, actors, clock, seat, g["winner"], len(g["moves"]), flush=True)
            require(g["winner"] is not None, "unresolved game")
    print("peak", torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    mode = os.environ["PLAY6"]
    from .a5_transition import allowed_training_sources

    baseline = bases()["G0"][1]
    sources = allowed_training_sources(
        game="chess",
        anchor=baseline,
        protocol=digest(pr.DOC / "PROTOCOL.md"),
        attempts=[],
        witness=[],
        exclusions=[],
    )
    play(mode, mode == "mix" and "opponent" in sources)
