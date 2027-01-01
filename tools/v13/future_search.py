"""Same-tree midgame interventions and single-server trials with a fixed arrival clock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gc
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time

from . import dev_replay as d, future_mid as m, online_stream as old, paid_memgpu as gpu
from .dev_replay import require, digest
from .online_policy import Pair
from .paid_continue import t, prev, a

from .paid_leaf import Trace, BASE
from .dev_equal import Meter
from .online_wall_audit import Pair as WallPair

LIVE = m.ROOT / "roots/build.sha"
TIMED = "fd7c1727bd51064446c378a646f7a20ce0ebafb4c745c4ac4ac009b39ebbfedd"


def check_tree(rec, a, b, seed):
    active = a["sims_total"] == 48
    ticket = rec["ticket"]
    require(
        active == (ticket is not None)
        and rec["prefix"] == (dict(a, seed=seed) if active else None),
        "prefix",
    )
    require(rec["actual"] == (b if active and ticket["buy"] else a), "endpoint")


def deadline(j, finish):
    require(j >= 0 and finish >= j * m.PERIOD, "before release")
    return finish - j * m.PERIOD <= m.D


def session(k, model, shared, inv, exe, ref, **kwargs):
    from .arena_adapter import PairedArenaSession

    cp = d.MODELS[model]
    obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
    s = PairedArenaSession(
        lane=k,
        rc_bin=exe,
        ref_bin=ref,
        ref_protocol="v13",
        warmup_requests=0,
        ckpt_path=d.ASSETS / "models" / cp,
        obs_path=d.ASSETS / "observers" / obs,
        shared_model=shared,
        **kwargs,
    )
    require(
        s.ckpt_sha == inv["models"][cp] and s.obs_sha == inv["observers"][obs],
        "checkpoint",
    )
    return s


def play(sess, k, x, pool, sock, ctrl):
    srv, gs = sess.rc_srv, sess.rc_gs
    sess._reset_game(srv)
    req = d.request(k, x["moves"], d.A, x["seed"], True, "virtual")
    job = pool.submit(t.measure, srv, gs, req)
    client = prev.wait_channel(sock, job)
    prefix = ticket = None
    dt = 0
    if client is not None:
        with client:
            client.settimeout(4)
            with client.makefile("rb") as f:
                prefix = json.loads(f.readline(65536))
            require(
                set(prefix) == set(t.FIELDS) | {"seed"}
                and prefix["seed"] == x["seed"]
                and prefix["sims_total"] == 48
                and prefix["chosen_idx"] in x["legal"],
                "short",
            )
            start = time.perf_counter_ns()
            ticket = ctrl.request(
                dict(
                    short={q: prefix[q] for q in a.FIELDS},
                    moves=x["moves"],
                    legal=x["legal"],
                )
            )
            dt = time.perf_counter_ns() - start
            client.sendall(b"1" if ticket["buy"] else b"0")
    got = job.result()
    z = got["response"]
    require(
        z["evaluator_sha256"] == sess.ckpt_sha
        and z["observer_sha256"] == sess.obs_sha
        and z["clock"] == "virtual"
        and z["controller_mode"] == d.A
        and z["gpu_blocks"] == len(got["work"]["requests"]) >= 1
        and z["chosen_idx"] in x["legal"],
        "origin " + str(z)[:1500],
    )
    require(
        (
            z["sims_total"] < 48
            if ticket is None
            else (z["sims_total"] > 48 if ticket["buy"] else z["sims_total"] == 48)
        ),
        "duration",
    )
    if ticket is not None:
        ctrl.finish(z["chosen_idx"])
    return dict(
        prefix=prefix,
        ticket=ticket,
        decision_ns=dt,
        actual={f: z[f] for f in t.FIELDS},
        keys=gs.worker.extra["keys"],
        work=got["work"],
        rtt=got["rtt_ns"],
    )


def measure(sess, lane, r, blocks):
    srv, gs = sess.ref_srv, sess.ref_gs
    sess._reset_game(srv)
    req = d.request(lane, r["moves"], d.A, r["seed"], True, "virtual")
    req["virtual_clock_blocks"] = blocks
    got = t.measure(srv, gs, req)
    z = got["response"]
    require(
        z["observer_sha256"] == sess.obs_sha
        and z["evaluator_sha256"] == sess.ckpt_sha
        and z["clock"] == "virtual"
        and z["controller_mode"] == d.A
        and z["chosen_idx"] in r["legal"],
        "identity",
    )
    require(z["gpu_blocks"] == len(got["work"]["requests"]) >= 1, "neural cost")
    return dict(
        actual={k: z[k] for k in t.FIELDS},
        work=got["work"],
        rtt=got["rtt_ns"],
        **gs.worker.extra,
    )


def roots(path, k, model, shared, inv, exe, cases):
    base = Path(os.environ["BIN"])
    require(digest(base) == BASE, "base build")
    with (
        tempfile.TemporaryDirectory() as td,
        socket.socket(socket.AF_UNIX) as sock,
        ThreadPoolExecutor(1) as pool,
    ):
        addr = str(Path(td) / "one")
        old.prev.o.bind_serial(sock, addr)
        with (
            closing(
                session(
                    k, model, shared, inv, exe, base, rc_env={"QUARTZ_TREE_PROBE": addr}
                )
            ) as sess,
            path.open("x") as f,
        ):
            sess.rc_gs.worker = Trace(sess.rc_gs.worker)
            sess.ref_gs.worker = Trace(sess.ref_gs.worker)
            ctrl = {z: Pair(z) for z in m.LIVE}
            for x in cases:
                i = x["i"]
                live = {
                    z: play(sess, k, x, pool, sock, ctrl[z])
                    for z in (m.LIVE if i % 2 else m.LIVE[::-1])
                }
                end = {
                    n: measure(sess, k, x, n)
                    for n in (m.HORIZONS if i % 2 else m.HORIZONS[::-1])
                }
                for n, r in end.items():
                    require(
                        0 < r["actual"]["sims_total"] <= n * 16
                        and 0 < r["actual"]["blocks"] <= n,
                        "length",
                    )
                for r in live.values():
                    check_tree(r, end[3]["actual"], end[10]["actual"], x["seed"])
                    actual = end[10 if r["ticket"] and r["ticket"]["buy"] else 3]
                    require(
                        r["work"] == actual["work"] and r["keys"] == actual["keys"],
                        "endpoint work",
                    )
                f.write(d.encode(dict(i=i, seed=x["seed"], live=live, end=end)) + "\n")


def timed(path, k, model, shared, inv, exe, cases):
    traces = {}
    with path.open("x") as f:
        for phase in (0, 1):
            idx = (m.LANES.index(k) + m.MODELS.index(model)) % len(m.WALL)
            order = m.WALL[idx:] + m.WALL[:idx]
            for mode in order if phase == 0 else order[::-1]:
                arm = "native" if mode == "pace" else mode
                tr = path.with_suffix(f".{phase}.{mode}.trace")
                env = dict(QUARTZ_WALL_PAIR=arm, QUARTZ_DEV_LATENCY_LOG=str(tr))
                side = (phase + m.LANES.index(k)) % 2
                with closing(
                    session(
                        k,
                        model,
                        shared,
                        inv,
                        exe,
                        exe,
                        **{("rc_env", "ref_env")[side]: env},
                    )
                ) as sess:
                    gs = (sess.rc_gs, sess.ref_gs)[side]
                    gs.worker = Meter(gs.worker)
                    for w in range(2):
                        req = d.request(k, [], d.A, 98000 + w, True, "virtual")
                        req["virtual_clock_blocks"] = 1
                        require(
                            "error" not in gpu.one(sess, side, req)["response"],
                            "warmup",
                        )
                    inputs = []
                    for x in cases if phase == 0 else cases[::-1]:
                        req = d.request(k, x["moves"], d.A, x["seed"], True, "wall")
                        if mode == "pace":
                            req["budget_us"] = m.PERIOD // 1000
                        inputs.append((x, req))
                    records = []
                    t = time.monotonic_ns()
                    for j, (x, req) in enumerate(inputs):
                        remain = t + j * m.PERIOD - time.monotonic_ns()
                        if remain > 0:
                            time.sleep(remain / 1e9)
                        start = time.monotonic_ns() - t
                        got = gpu.one(sess, side, req)
                        stop = time.monotonic_ns() - t
                        records.append(
                            dict(
                                phase=phase,
                                mode=mode,
                                side=side,
                                i=x["i"],
                                seed=x["seed"],
                                start=start,
                                stop=stop,
                                ok=deadline(j, stop),
                                **got,
                            )
                        )
                    for row, (x, req) in zip(records, inputs, strict=True):
                        z = row["response"]
                        require(
                            "error" not in z
                            and z["chosen_idx"] in x["legal"]
                            and z["observer_sha256"] == sess.obs_sha
                            and z["evaluator_sha256"] == sess.ckpt_sha
                            and z["budget_us"] == req["budget_us"]
                            and z["clock"] == "wall",
                            str(z)[:250],
                        )
                        f.write(d.encode(row) + "\n")
                tags = list(map(json.loads, tr.read_text().splitlines()))
                require(len(tags) == m.N + 2, "missing trace")
                pair = WallPair(arm)
                for row, tag in zip(records, tags[2:], strict=True):
                    pair.verify(
                        tag["wall_pair"], row["seed"], row["response"]["sims_total"]
                    )
                traces[tr.name] = digest(tr)
    return traces


HOST = os.environ.get("MID_READER_CPU") == "1"


def device():
    if HOST:
        from . import future_host

        return future_host.install()
    import torch

    require(torch.cuda.is_available(), "no CUDA")
    return torch.cuda.get_device_name()


def run(task, dest):
    import torch

    dev = device()
    from .worker_v13 import load_checkpoint_file

    torch.set_num_threads(1)
    require(
        task in ("roots", "wall")
        and not any(k.startswith(("Q170", "QUARTZ")) for k in os.environ),
        "environment",
    )
    panel = m.load()
    exe = (
        Path(os.environ["B2"])
        / ("midprobe" if task == "roots" else "onlinewall")
        / "target/release/mcts_demo"
    )
    require(
        digest(exe) == (LIVE.read_text().split()[0] if task == "roots" else TIMED),
        "search",
    )
    inv = d.load_assets()
    dest.mkdir()
    out = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        device=dev,
        binary=digest(exe),
        base=BASE,
        patch=digest(Path(__file__).with_name("future_mid.patch")),
        panel=digest(m.REPORT / "PANEL.json"),
        task=task,
        files={},
        weights={},
    )
    for model in m.MODELS:
        cp = d.MODELS[model]
        shared = load_checkpoint_file(d.ASSETS / "models" / cp)
        out["weights"][model] = inv["models"][cp]
        for k, rows in panel.items():
            path = dest / f"{model}-{k}.jsonl"
            if task == "roots":
                roots(path, k, model, shared, inv, exe, rows)
            else:
                out["files"].update(timed(path, k, model, shared, inv, exe, rows))
            out["files"][path.name] = digest(path)
            gc.collect()
            print(
                model,
                k,
                (None if HOST else torch.cuda.max_memory_reserved() / 2**20),
                flush=True,
            )
        del shared
    out["peak_mib"] = None if HOST else torch.cuda.max_memory_reserved() / 2**20
    (dest / f"{task.upper()}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
