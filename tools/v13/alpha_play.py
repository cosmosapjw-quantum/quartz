"""P1. Paired native wall-clock games, persisted once per six or twelve games."""

from contextlib import ExitStack, closing
import fcntl
import gc
import gzip
import json
import os
from pathlib import Path
import tempfile
import socket
from unittest.mock import patch

from . import alpha_play_plan as p, dev_replay as d
from .dev_replay import require, digest

PIN = "2fcab1acbfeffa94498a2006ce7faf8a80b3efbfc22b8bc9cccccef39698c708"


def native():
    return Path(os.environ["D_BUILD"]) / "native/release/mcts_demo"


def other(k):
    return "proof" if k in p.NATIVE else "raw"


def request(k, moves, seed, gate):
    require(
        k in d.GAMES and gate in (("proof", "veto") if k in p.NATIVE else ("raw",)),
        "gate",
    )
    req = d.request(k, moves, d.A, seed, True, "wall")
    if gate != "raw":
        req["gq4"] = gate
    return req


def contract():
    from . import dev_return as r, proto_retest as m

    plan = p.read(p.PLAN)
    require(
        digest(p.PLAN) == PIN
        and digest(p.PROTOCOL) == plan["protocol"]
        and digest(Path(p.__file__)) == plan["generator"]
        and digest(d.BIN) == d.BINARY,
        "protocol",
    )
    train = p.read(p.FIT / "TRAIN.json")
    require(
        train["training"] == plan["training"] and train["test"] == plan["evaluation"],
        "split",
    )
    hashes = {}
    for z in train["fits"]:
        name = f"{z['seed']}-{z['treatment']}.pt"
        require(
            z["verified_reload"]
            and digest(p.FIT / name) == z["checkpoint"]
            and name not in hashes,
            "weight",
        )
        hashes[name] = z["checkpoint"]
    require(set(hashes) == {f"{s}-{t}.pt" for s in p.SEEDS for t in p.MODELS}, "models")
    return dict(
        **d.DEV,
        binary=digest(native()),
        plan=PIN,
        runner=digest(Path(__file__)),
        server=digest(Path(r.__file__)),
        meter=digest(Path(m.__file__)),
        fit=digest(p.FIT / "TRAIN.json"),
        models=hashes,
    )


def drain(gs):
    for _ in range(2):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(2.0)
            peer.connect(gs.sock_path)
            with peer.makefile("rb") as line:
                hello = json.loads(line.readline(4096))
            require(
                hello["protocol"] == "QZ173"
                and hello["weights_sha256"] == gs.weights_sha256,
                "worker fence",
            )


def send(srv, req):
    client, gs, _ = srv
    watcher = gs.worker
    watcher.start("native")
    pos, expired = len(gs.batch_sizes), gs.expired_skips
    got = client.send(req, timeout_ms=12000)
    q = got["response"]
    require("error" not in q and "chosen_idx" in q, str(q.get("error")))
    # Successful prefetch can hit cache without a device request. A failed
    # optional call may already be in the worker queue. Fence a single-thread
    # worker twice after measuring the reply: first accept can share a poll
    # cycle with the old frame; the second accept runs after its dispatch.
    if q["late_dropped"]:
        drain(gs)
    with watcher.barrier.event:
        work = watcher.finish(gs.batch_sizes[pos:])
    return dict(**got, work=work, expired=gs.expired_skips - expired)


def play(enc, learn, k, op, s, rank, model, gate, seat, services):
    ids, moves = list(op["indices"]), list(op["moves"])
    for a in (model, "ref"):
        ok = services[a][0].send(dict(cmd="configure_prod", clear_cache=True))[
            "response"
        ]
        require(ok.get("configured"), "reset")
    state = enc.read(k, ids)
    turns = []
    while (
        not state["finished"]
        and state["legal"]
        and len(ids) < learn.SELFPLAY_MAX_PLIES[k]
    ):
        candidate = state["player"] == seat
        actor = model if candidate else "ref"
        actual_gate = gate if candidate else other(k)
        seed = p.search(k, rank) + len(ids)
        req = request(k, moves, seed, actual_gate)
        got = send(services[actor], req)
        q = got["response"]
        require(q["chosen_idx"] in state["legal"], "illegal action")
        require(("gq4" in q) == (k in p.NATIVE), "native mode not installed")
        turns.append(
            dict(
                ply=len(ids),
                actor=actor,
                gate=actual_gate,
                seed=seed,
                player=state["player"],
                request=d.fingerprint(req),
                **got,
            )
        )
        ids.append(q["chosen_idx"])
        moves.append(q["move_str"] if k == "chess" else ids[-1])
        state = enc.read(k, ids)
    final = state["finished"] or (
        k == "gomoku15_omok"
        and len(ids) == 224
        and not state["legal"]
        and state["outcome_p1"] == 0
        and state["player"] == 1
    )
    require(final or len(ids) == learn.SELFPLAY_MAX_PLIES[k], "aborted")
    result = {1: "W", 0: "D", -1: "L"}[seat * state["outcome_p1"]] if final else "C"
    return dict(
        lane=k,
        seed=s,
        rank=rank,
        opening=op["opening_hash"],
        model=model,
        mode=gate,
        seat=seat,
        moves=moves,
        result=result,
        turns=turns,
    )


def stem(s, k, j):
    return p.ROOT / f"{s}-{k}-{j}"


def read(s, k, j, key):
    rec = p.read(stem(s, k, j).with_suffix(".json"))
    path = stem(s, k, j).with_suffix(".jsonl.gz")
    require(
        not path.is_symlink() and rec["contract"] == key and digest(path) == rec["sha"],
        "sealed records",
    )
    return rec


def commit(path, data):
    with tempfile.NamedTemporaryFile(dir=p.ROOT, mode="w", delete=False) as f:
        f.write(d.encode(data) + "\n")
    os.link(f.name, path)
    os.unlink(f.name)


def rounds(learn, r, m, torch, s, k, enc, nets, inv, design, plan):
    from .fusion_reader import PANEL

    key = d.fingerprint(design)
    if all(stem(s, k, j).with_suffix(".json").exists() for j in range(3)):
        for j in range(3):
            read(s, k, j, key)
        return
    with gzip.open(PANEL / (k + ".jsonl.gz"), "rt") as f:
        probe = next(x for x in map(json.loads, f) if x["role"] == "eval")["games"][0][
            "rows"
        ][0]
    obs = d.ASSETS / "observers" / f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"
    osum = inv["observers"][obs.name]
    with ExitStack() as st:
        tmp = Path(st.enter_context(tempfile.TemporaryDirectory(prefix="qa2-")))
        services = {}
        bindings = {}
        for i, a in enumerate((*p.MODELS, "ref")):
            model = "OO" if a == "ref" else a
            path = p.FIT / f"{s}-{model}.pt"
            sha = design["models"][path.name]
            with patch.object(r, "BIN", native()):
                service = r.configure(
                    st, k, probe, nets[model], path, sha, obs, osum, tmp / f"{a}.sock"
                )
            client, gs, diff = service
            gs.worker = m.JoinedMeter(gs.worker)
            st.callback(gs.worker.detach)
            services[a] = service
            warm = d.request(k, [], d.A, 717001, True, "virtual")
            warm["virtual_clock_blocks"] = 1
            send(service, warm)
            bindings[a] = dict(model=sha, observer=osum, diff=diff)
        for j, op in enumerate(plan["ops"][k]):
            path = stem(s, k, j)
            marker = path.with_suffix(".json")
            if marker.exists():
                read(s, k, j, key)
                continue
            offsets = {
                a: (len(gs.batch_sizes), gs.expired_skips, gs.slow_peer_drops)
                for a, (_, gs, _) in services.items()
            }
            results = []
            with (
                tempfile.NamedTemporaryFile(
                    dir=p.ROOT, prefix=path.name + "-", suffix=".partial", delete=False
                ) as temp,
                gzip.open(temp, "wt", compresslevel=1) as file,
            ):
                for model, gate, seat in p.schedule(s, k, j):
                    game = play(enc, learn, k, op, s, j, model, gate, seat, services)
                    file.write(d.encode(game) + "\n")
                    results.append((game["result"], len(game["turns"])))
            counts = {}
            for a, (_, gs, _) in services.items():
                start, ex, drop = offsets[a]
                rows = gs.batch_sizes[start:]
                counts[a] = dict(
                    calls=len(rows),
                    rows=sum(rows),
                    expired=gs.expired_skips - ex,
                    drops=gs.slow_peer_drops - drop,
                )
            raw = path.with_suffix(".jsonl.gz")
            if raw.exists():
                raise ValueError("unsealed raw file")
            os.link(temp.name, raw)
            os.unlink(temp.name)
            commit(
                marker,
                dict(
                    contract=key,
                    bindings=bindings,
                    counters=counts,
                    gpu=torch.cuda.get_device_name(),
                    peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                    sha=digest(raw),
                    results=results,
                ),
            )
            read(s, k, j, key)
            print(s, k, j, len(results), sum(n for _, n in results), flush=True)


def run():
    import torch
    from . import dev_learning as learn, dev_return as r, proto_retest as m

    require(torch.cuda.is_available(), "CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    plan = p.read(p.PLAN)
    design = contract()
    file = p.ROOT / "design.json"
    if not file.exists():
        commit(file, design)
    require(p.read(file) == design, "identity")
    inv = d.load_assets()
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        for s in p.SEEDS:
            files = {t: p.FIT / f"{s}-{t}.pt" for t in p.MODELS}
            nets = {
                t: r.load_network(f, s, design["models"][f.name])
                for t, f in files.items()
            }
            for k in d.GAMES:
                rounds(learn, r, m, torch, s, k, enc, nets, inv, design, plan)
                gc.collect()
                torch.cuda.empty_cache()
            del nets


if __name__ == "__main__":
    with (p.ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
