"""Five concurrent game contexts. One controller per method, processing observed prefixes."""

from contextlib import ExitStack, closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import socket
import sys
import tempfile
from . import online_verify as z
from . import paid_retest as r
from .paid_continue import c, d, prev, t, play, Trace, DEV, require, digest
from .online_policy import Pair

MODES = ("first", "coin", "u", "reentry")


def inputs():
    require(digest(z.PANEL) == z.PIN, "panel")

    def lane(k):
        with z.PANEL.open() as f:
            for x in map(json.loads, f):
                if x["lane"] == k:
                    yield x["moves"], x["legal"]

    streams = {k: lane(k) for k in c.LANES}
    i = 0
    while streams:
        for k in list(streams):
            item = next(streams[k], None)
            if item is None:
                del streams[k]
                continue
            yield (
                k,
                dict(
                    i=i,
                    seed=5501000 + c.LANES.index(k) * 1000 + i,
                    moves=item[0],
                    legal=item[1],
                ),
            )
        i += 1


def run(dest):
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    root = r.p.ROOT / "continue"
    exe = Path(os.environ["B2"]) / "continue/target/release/mcts_demo"
    base = Path(os.environ["BIN"])
    require(
        digest(exe) == (root / "build.sha").read_text().split()[0]
        and digest(base) == r.p.BASE,
        "build",
    )
    inv = d.load_assets()
    dest.mkdir()
    out = dict(
        **DEV,
        device=torch.cuda.get_device_name(),
        source=digest(Path(__file__)),
        binary=digest(exe),
        baseline=r.p.BASE,
        panel=z.PIN,
        models={},
    )
    for m in c.MODELS:
        cp = d.MODELS[m]
        shared = load_checkpoint_file(d.ASSETS / "models" / cp)
        log = dest / (m + ".jsonl")
        with (
            tempfile.TemporaryDirectory() as td,
            socket.socket(socket.AF_UNIX) as sock,
            ThreadPoolExecutor(1) as pool,
            ExitStack() as stack,
            log.open("x") as f,
        ):
            path = str(Path(td) / "quota")
            prev.o.bind_serial(sock, path)
            sessions = {}
            for k in c.LANES:
                obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
                sess = stack.enter_context(
                    closing(
                        PairedArenaSession(
                            lane=k,
                            rc_bin=exe,
                            ref_bin=base,
                            ref_protocol="v13",
                            ckpt_path=d.ASSETS / "models" / cp,
                            obs_path=d.ASSETS / "observers" / obs,
                            shared_model=shared,
                            warmup_requests=0,
                            rc_env={"QUARTZ_TREE_PROBE": path},
                        )
                    )
                )
                require(
                    sess.ckpt_sha == inv["models"][cp]
                    and sess.obs_sha == inv["observers"][obs],
                    "weights",
                )
                sess.rc_gs.worker = Trace(sess.rc_gs.worker)
                sessions[k] = sess
            ctrl = {mode: Pair(mode) for mode in MODES}
            for ix, (k, x) in enumerate(inputs()):
                rows = {
                    s: play(sessions[k], k, x, pool, sock, ctrl[s])
                    for s in (MODES if ix % 2 else MODES[::-1])
                }
                t.log(f, dict(k=k, i=x["i"], rows=rows))
            require(
                len({x.i for x in ctrl.values()}) == 1
                and all(0 <= x.b <= x.i % 2 for x in ctrl.values()),
                "opportunity count",
            )
        out["models"][m] = dict(raw=digest(log), checkpoint=inv["models"][cp])
        print(m, flush=True)
        del sessions, shared, sess
    out["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "manifest.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
