"""Prospective paired 8 ms GPU games. Reuse a warmed process, never game state."""

from contextlib import ExitStack, closing
import gc
import gzip
import json
from pathlib import Path
import tempfile
from time import monotonic_ns
from . import (
    a3_clock as c,
    a3_runtime as rt,
    a3_package as base,
    a4_data as a,
    dev_replay as d,
)
from .a4_cost import ProofCache
from .dev_replay import require, digest, fingerprint

ARMS = ("A3", "CC", "PR", "TR", "STAT", "FAST")
KEYS = ("ref", *ARMS[:-1])
DEST = a.ROOT / "clock/raw"
read = c.p.read


def seed(k, i):
    return 8100000 + 10000 * list(d.GAMES).index(k) + 1000 * i


def order(k, i):
    rev = (list(d.GAMES).index(k) + i) % 2
    return [
        (arm, side)
        for arm in (ARMS[::-1] if rev else ARMS)
        for side in ((-1, 1) if rev else (1, -1))
    ]


def key(arm):
    return "TR" if arm == "FAST" else arm


def assets():
    manifest = read(a.DOC / "MODEL.json")
    paths = c.assets()
    result = {"ref": paths["ref"], "A3": paths["TR"]}
    for arm in ("CC", "PR", "TR", "STAT"):
        name = "TR" if arm == "STAT" else arm
        path = a.ROOT / "signal/fit" / f"{c.SEED}-{name}.pt"
        pin = next(
            z["checkpoint"]
            for z in manifest["fits"]
            if z["seed"] == c.SEED and z["treatment"] == name
        )
        require(pin == digest(path), "asset")
        result[arm] = path, pin
    return result


def game(k, op, i, side, arm, services, enc, solver, learn):
    ids, moves = list(op["indices"]), list(op["moves"])
    for srv in (services["ref"], services[key(arm)]):
        require(
            srv[0].send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "reset",
        )
    state = enc.read(k, ids)
    cache = ProofCache()
    turns = []
    failure = None
    while (
        not state["finished"]
        and state["legal"]
        and len(ids) < learn.SELFPLAY_MAX_PLIES[k]
    ):
        actor = arm if state["player"] == side else "ref"
        req = c.play.request(k, moves, seed(k, i) + len(ids), c.gate(k))
        start = monotonic_ns()
        dec = cache.before(solver, k, moves) if actor == "FAST" else None
        pre = monotonic_ns() - start
        if dec is None:
            try:
                got = c.play.send(services[key(actor)], req)
            except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                failure = dict(
                    actor=actor,
                    error=type(exc).__name__,
                    detail=str(exc)[:180],
                    ns=monotonic_ns() - start,
                    ply=len(ids),
                )
                break
            res = got["response"]
            action = res["chosen_idx"]
            label = res["move_str"] if k == "chess" else action
            ns = got["e2e_ns"] + pre
        else:
            got = dec
            action = label = dec["action"]
            ns = pre
        require(action in state["legal"], "illegal action")
        turns.append(
            dict(
                got,
                actor=actor,
                action=action,
                ns=ns,
                pre=pre,
                request=d.fingerprint(req),
                seed=req["seed"],
            )
        )
        ids.append(action)
        moves.append(label)
        state = enc.read(k, ids)
    done = state["finished"] or (
        k == "gomoku15_omok"
        and len(ids) == 224
        and not state["legal"]
        and state["outcome_p1"] == 0
        and state["player"] == 1
    )
    require(done or failure or len(ids) == learn.SELFPLAY_MAX_PLIES[k], "incomplete")
    result = {1: "W", 0: "D", -1: "L"}[side * state["outcome_p1"]] if done else "C"
    return dict(
        lane=k,
        rank=i,
        model=arm,
        seat=side,
        result=result,
        opening=op["opening_hash"],
        moves=moves,
        ids=ids,
        turns=turns,
        failure=failure,
    )


def run():
    import torch
    from . import dev_learning as learn

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = assets()
    ops = read(a.DOC / "opens.json")["clock"]
    require(
        digest(c.play.native()) == base.NATIVE and digest(d.BIN) == d.BINARY, "binary"
    )
    root = a.prev.ROOT / "install" / base.NAME
    require(digest(root / "bin/endings") == digest(a.SOLVER), "solver")
    inv = d.load_assets()
    contract = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        cost=digest(Path(__file__).with_name("a4_cost.py")),
        engine=base.NATIVE,
        solver=digest(a.SOLVER),
        protocol=digest(a.DOC / "PROTOCOL.md"),
        ops=fingerprint(ops),
        weights={k: h for k, (_, h) in paths.items()},
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    DEST.mkdir(exist_ok=True)
    with closing(learn.PlanesEncoder(d.BIN)) as enc, ExitStack() as lifetime:
        solver = rt.solver(lifetime, root)
        for k in d.GAMES:
            file = DEST / (k + ".gz")
            meta = DEST / (k + ".json")
            if meta.exists():
                m = read(meta)
                require(
                    m["contract"] == contract and m["raw"] == digest(file), "resume"
                )
                continue
            obs = d.ASSETS / "observers" / f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"
            osh = inv["observers"][obs.name]
            probe = dict(enc.read(k, []), lane=k, ply=0)
            print("start", k, flush=True)
            with ExitStack() as st:
                tmp = Path(st.enter_context(tempfile.TemporaryDirectory()))
                stacks = {name: st.enter_context(ExitStack()) for name in KEYS}

                def make(
                    name, stacks=stacks, k=k, probe=probe, tmp=tmp, obs=obs, osh=osh
                ):
                    return c.service(
                        stacks[name],
                        k,
                        name,
                        probe,
                        tmp,
                        paths,
                        obs,
                        osh,
                        name != "ref",
                    )

                services = {name: make(name) for name in KEYS}
                results = []
                with gzip.open(file, "xt", compresslevel=1) as stream:
                    for i, op in enumerate(ops[k]):
                        require(
                            learn.symmetry_orbit_key_v174(
                                k, enc.read(k, op["indices"])
                            )[2]
                            == op["opening_hash"],
                            "opening",
                        )
                        for arm, side in order(k, i):
                            g = game(k, op, i, side, arm, services, enc, solver, learn)
                            stream.write(d.encode(g) + "\n")
                            results.append([i, arm, side, g["result"], len(g["turns"])])
                            if g["failure"]:
                                r = key(g["failure"]["actor"])
                                print(
                                    "retire", k, i, arm, side, g["failure"], flush=True
                                )
                                del services[r]
                                stacks[r].close()
                                gc.collect()
                                services[r] = make(r)
                record = dict(
                    contract=contract,
                    observer=osh,
                    raw=digest(file),
                    results=results,
                    peak=torch.cuda.max_memory_reserved() / 2**20,
                )
                meta.write_text(json.dumps(record, indent=2) + "\n")
                print(
                    k,
                    len(results),
                    sum(z[-1] for z in results),
                    record["peak"],
                    flush=True,
                )
                del services
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
