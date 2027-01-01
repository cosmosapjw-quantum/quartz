"""Paired CUDA MCTS with separate calibrated-work and 8 ms wall-clock panels."""

from contextlib import ExitStack, closing
import gc
import gzip
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
from . import a3_data as a, alpha_play as play, alpha_play_plan as p, dev_replay as d
from .dev_replay import digest, require, fingerprint
from .alpha_runtime import network
from .alpha_package import NATIVE
from .alpha_bench import arm_order

ROOT = a.ROOT / "clock"
ARMS = ("OO", "CC", "PR", "TR", "STAT")
FIT = a.ROOT / "model/fit"
SEED = 4109201


def gate(k):
    return "veto" if k in p.NATIVE else "raw"


def seed(k, i):
    return 7600000 + 10000 * list(d.GAMES).index(k) + 1000 * i


def order(k, i):
    reverse = (list(d.GAMES).index(k) + i) % 2
    return [
        (arm, seat)
        for arm in (ARMS[::-1] if reverse else ARMS)
        for seat in ((-1, 1) if reverse else (1, -1))
    ]


def assets():
    refs = p.read(p.FIT / "TRAIN.json")
    now = p.read(FIT / "MODEL.json")
    paths = {}
    for name in (*ARMS, "ref"):
        mode = {"ref": "OO", "STAT": "TR"}.get(name, name)
        src = p.FIT if mode == "OO" else FIT
        meta = refs if mode == "OO" else now
        path = src / f"{SEED}-{mode}.pt"
        h = next(
            x["checkpoint"]
            for x in meta["fits"]
            if x["seed"] == SEED and x["treatment"] == mode
        )
        require(digest(path) == h, "weight")
        paths[name] = (path, h)
    return paths


def service(stack, k, name, probe, tmp, paths, obs, osh, fast):
    from . import dev_return as r, proto_retest as m
    from .a3_worker import Captured

    path, h = paths[name]
    with (
        patch.object(r, "BIN", play.native()),
        patch.object(r, "Worker170", Captured if fast else r.Worker170),
    ):
        srv = r.configure(
            stack,
            k,
            probe,
            network(path, True),
            path,
            h,
            obs,
            osh,
            tmp / f"{name}.sock",
        )
    client, gs, _ = srv
    gs.worker = m.JoinedMeter(gs.worker)
    stack.callback(gs.worker.detach)
    if name == "STAT":
        cfg = client.send(
            dict(cmd="configure_prod", observer_path="stat", clear_cache=True)
        )["response"]
        require(
            cfg["configured"] and cfg["observer_sha256"] is None, "statistical observer"
        )
    warm = d.request(k, [], d.A, 712352, True, "virtual")
    warm["virtual_clock_blocks"] = 1
    q = play.send(srv, warm)["response"]
    require(
        q["evaluator_sha256"] == h
        and q["observer_sha256"] == (None if name == "STAT" else osh),
        "service identity",
    )
    return srv


def fixed(k, services, ops):
    out = []
    for phase in (0, 1):
        for i in range(12):
            j = i if not phase else 11 - i
            op = ops[j % 3]
            req = d.request(k, op["moves"], d.A, 7900000 + j, True, "virtual")
            req["virtual_clock_blocks"] = 4
            if k in p.NATIVE:
                req["gq4"] = "veto"
            pair = {}
            for z in arm_order(phase, i, 12):
                name = ("ref", "OO")[z]
                srv = services[name]
                require(
                    srv[0].send(dict(cmd="configure_prod", clear_cache=True))[
                        "response"
                    ]["configured"],
                    "reset",
                )
                t = play.send(srv, req)
                q = t["response"]
                pair[name] = dict(
                    time=t["e2e_ns"],
                    state=[
                        q["chosen_idx"],
                        q["root_value"],
                        q["visit_probs"],
                        q["blocks"],
                        q["sims_total"],
                        q["gpu_blocks"],
                        q.get("gq4", {}).get("first"),
                        t["work"]["requests"],
                        t["work"]["graphs"],
                    ],
                )
            require(
                pair["OO"]["state"] == pair["ref"]["state"], "fixed-work difference"
            )
            out.append(pair)
    return out


def run():
    import torch
    from . import dev_learning as learn

    plan = p.read(a.DOC / "opens.json")["clock"]
    paths = assets()
    require(digest(play.native()) == NATIVE and digest(d.BIN) == d.BINARY, "binary")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inv = d.load_assets()
    contract = dict(
        **d.DEV,
        binary=NATIVE,
        weights={k: h for k, (_, h) in paths.items()},
        ops=fingerprint(plan),
        source=digest(Path(__file__)),
        worker=digest(Path(__file__).with_name("a3_worker.py")),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        protocol=digest(a.DOC / "PROTOCOL.md"),
    )
    dest = ROOT / "raw"
    dest.mkdir(exist_ok=True)
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        patch.object(p, "search", seed),
        patch.object(play, "other", gate),
    ):
        for k, ops in plan.items():
            file = dest / (k + ".gz")
            mark = dest / (k + ".json")
            if mark.exists():
                record = p.read(mark)
                require(
                    record["contract"] == contract and record["raw"] == digest(file),
                    "resume",
                )
                continue
            obs = d.ASSETS / "observers" / f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"
            osh = inv["observers"][obs.name]
            probe = dict(enc.read(k, []), lane=k, ply=0)
            with ExitStack() as stack:
                tmp = Path(
                    stack.enter_context(tempfile.TemporaryDirectory(prefix="q3-"))
                )
                services = {
                    name: service(
                        stack, k, name, probe, tmp, paths, obs, osh, name != "ref"
                    )
                    for name in paths
                }
                bench = fixed(k, services, ops)
                offsets = {
                    name: (len(s.batch_sizes), s.expired_skips, s.slow_peer_drops)
                    for name, (_, s, _) in services.items()
                }
                results = []
                part = dest / (k + ".partial")
                require(
                    not file.exists() and not part.exists(), "inspect prior partial"
                )
                with gzip.open(part, "xt", compresslevel=1) as stream:
                    for i, op in enumerate(ops):
                        require(
                            learn.symmetry_orbit_key_v174(
                                k, enc.read(k, op["indices"])
                            )[2]
                            == op["opening_hash"],
                            "opening",
                        )
                        for arm, seat in order(k, i):
                            g = play.play(
                                enc, learn, k, op, SEED, i, arm, gate(k), seat, services
                            )
                            stream.write(d.encode(g) + "\n")
                            results.append((arm, seat, g["result"], len(g["turns"])))
                counters = {}
                for name, (_, s, diff) in services.items():
                    start, expired, drops = offsets[name]
                    batches = s.batch_sizes[start:]
                    counters[name] = dict(
                        calls=len(batches),
                        rows=sum(batches),
                        expired=s.expired_skips - expired,
                        drops=s.slow_peer_drops - drops,
                        diff=diff,
                    )
                os.link(part, file)
                part.unlink()
                mark.write_text(
                    d.encode(
                        dict(
                            contract=contract,
                            observer=osh,
                            counters=counters,
                            raw=digest(file),
                            results=results,
                            fixed=bench,
                            peak=torch.cuda.max_memory_reserved() / 2**20,
                        )
                    )
                )
                print(k, len(results), sum(q[-1] for q in results), flush=True)
                del services, s
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
