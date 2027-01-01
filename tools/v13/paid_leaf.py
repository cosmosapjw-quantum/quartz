"""Match 160-simulation continuations, deciding on the first actual uncached leaf."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json
import os
import socket
import tempfile
import time
import sys
from . import jan_stream as prev, deep_tree as t, dev_replay as d
from .dev_equal import Meter, state_key
from .deep_transfer import LANES
from .dev_replay import require

ROOT = d.OUT / "paid01"
BASE = "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"
PANEL = {6: d.OUT / "jan01/panel/six/panel.jsonl", 8: ROOT / "panel/new/panel.jsonl"}
MODELS = ("Gen2-174", "Combo171")
N = 96


class Trace(Meter):
    def run_rows(self, rows, vectorized=True):
        start = time.perf_counter_ns()
        values = super().run_rows(rows, vectorized)
        self.active.setdefault("timing", []).append(
            [time.perf_counter_ns() - start, *[int(x) for x in values[1:]]]
        )
        self.active.setdefault("keys", []).append([state_key(x) for x in rows])
        return values

    def finish(self, observed_batches):
        record = super().finish(observed_batches)
        self.extra = {k: record[k] for k in ("timing", "keys")}
        return record


def play(sess, pool, listener, lane, r, decide):
    ref = decide is None
    srv, gs = (sess.ref_srv, sess.ref_gs) if ref else (sess.rc_srv, sess.rc_gs)
    sess._reset_game(srv)
    req = d.request(lane, r["moves"], d.A, r["seed"], True, "virtual")
    evidence = {"offer": None, "buy": False}
    job = pool.submit(t.measure, srv, gs, req)
    if not ref:
        channel = prev.wait_channel(listener, job)
        if channel is not None:
            with channel:
                channel.settimeout(5)
                with channel.makefile("rb") as f:
                    prefix = json.loads(f.readline(65536))
                t.verify_prefix(prefix, r)
                start = time.perf_counter_ns()
                ticket = decide(dict(moves=r["moves"], legal=r["legal"], short=prefix))
                paid = bool(ticket["buy"])
                evidence = dict(
                    offer=prefix,
                    buy=paid,
                    ticket=ticket,
                    controller_ns=time.perf_counter_ns() - start,
                )
                channel.sendall(b"1" if paid else b"0")
    got = job.result()
    z = got["response"]
    require(
        z["observer_sha256"] == sess.obs_sha
        and z["evaluator_sha256"] == sess.ckpt_sha
        and z["controller_mode"] == d.A
        and z["clock"] == "virtual"
        and z["chosen_idx"] in r["legal"],
        "identity",
    )
    require(
        z["gpu_blocks"] == len(got["work"]["requests"]) == 1 + int(evidence["buy"]),
        "missing or unsolicited extra inference",
    )
    if evidence["offer"] is not None:
        require(z["sims_total"] == 160, "suffix")
    return dict(
        **evidence,
        actual={k: z[k] for k in t.FIELDS},
        work=got["work"],
        rtt=got["rtt_ns"],
        **gs.worker.extra,
    )


def pair(off, on):
    require(
        off["offer"] == on["offer"]
        and not off["buy"]
        and on["buy"] == (on["offer"] is not None),
        "opportunity",
    )
    z = off["actual"]
    if not on["buy"]:
        require(
            t.same(z, on["actual"])
            and off["work"] == on["work"]
            and off["keys"] == on["keys"],
            "no opportunity",
        )
    else:
        require(z["sims_total"] == on["actual"]["sims_total"] == 160, "sims")
        require(
            off["keys"] == on["keys"][:1]
            and len(on["keys"][1]) == 1
            and on["keys"][1][0] not in off["keys"][0],
            "leaf reuse",
        )
        w, q = off["work"], on["work"]
        require(
            q["graphs"] == w["graphs"] + [[1, 1]]
            and q["requests"] == w["requests"] + [1]
            and q["slots"] == w["slots"] + 1
            and q["real_rows"] == w["real_rows"] + 1,
            "bill",
        )


def inputs(size, lane):
    i = 0
    with PANEL[size].open() as f:
        for row in map(json.loads, f):
            if row["lane"] != lane:
                continue
            seed = (5101000 if size == 6 else 5201000) + 1000 * LANES.index(lane) + i
            yield dict(i=i, seed=seed, moves=row["moves"], legal=row["legal"])
            i += 1


def record(sess, pool, listener, lane, size, model, log, smoke):
    count = 0
    for r in inputs(size, lane):
        i = r["i"]
        flags = (0, 1) if i % 2 == 0 else (1, 0)
        items = {
            b: play(sess, pool, listener, lane, r, lambda _, b=b: dict(buy=bool(b)))
            for b in flags
        }
        off, on = items[0], items[1]
        pair(off, on)
        if i < 4 or i % 32 == 0:
            ref = play(sess, pool, listener, lane, r, None)
            require(
                t.same(ref["actual"], off["actual"])
                and off["work"] == ref["work"]
                and ref["keys"] == off["keys"],
                "original control",
            )
        else:
            ref = None
        count += int(on["buy"])
        t.log(log, dict(**r, cpu=off, gpu=on, ref=ref))
        if (smoke and i >= 4) or (size == 6 and i >= 191) or (size == 8 and count >= N):
            break
    return dict(arrivals=i + 1, offers=count)


def run(dest, size, models, fn, smoke=False):
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    exe = Path(os.environ["B2"]) / "probe/target/release/mcts_demo"
    base = Path(os.environ["BIN"])
    require(
        d.digest(base) == BASE
        and d.digest(exe) == (ROOT / "probe/build.sha").read_text().split()[0],
        "binaries",
    )
    inv = d.load_assets()
    require(
        d.digest(PANEL[size])
        == json.loads(PANEL[size].with_name("origin.json").read_text())["panel"],
        "panel",
    )
    dest.mkdir()
    report = dict(
        **d.DEV,
        binary=d.digest(exe),
        baseline=BASE,
        device=torch.cuda.get_device_name(),
        source=d.digest(Path(__file__)),
        panel=d.digest(PANEL[size]),
        size=size,
        models={},
    )
    for model in models:
        path = d.MODELS[model]
        shared = load_checkpoint_file(d.ASSETS / "models" / path)
        with (
            tempfile.TemporaryDirectory() as td,
            socket.socket(socket.AF_UNIX) as listener,
            ThreadPoolExecutor(1) as pool,
        ):
            sock = str(Path(td) / "paid")
            prev.o.bind_serial(listener, sock)
            lanes = {}
            for k in LANES:
                obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
                p = dest / (model + "-" + k + ".jsonl")
                with (
                    closing(
                        PairedArenaSession(
                            lane=k,
                            rc_bin=exe,
                            ref_bin=base,
                            ref_protocol="v13",
                            ckpt_path=d.ASSETS / "models" / path,
                            obs_path=d.ASSETS / "observers" / obs,
                            shared_model=shared,
                            warmup_requests=0,
                            rc_env={"QUARTZ_PAID_PROBE": sock},
                        )
                    ) as sess,
                    p.open("x") as log,
                ):
                    require(
                        sess.ckpt_sha == inv["models"][path]
                        and sess.obs_sha == inv["observers"][obs],
                        "weights",
                    )
                    for gs in (sess.rc_gs, sess.ref_gs):
                        gs.worker = Trace(gs.worker)
                    counts = fn(sess, pool, listener, k, size, model, log, smoke)
                    print(model, k, counts, flush=True)
                lanes[k] = dict(
                    **counts, observer=inv["observers"][obs], raw=d.digest(p)
                )
            report["models"][model] = dict(checkpoint=inv["models"][path], lanes=lanes)
        del shared
    report["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    require(mode in ("smoke", "six", "eight"), "mode")
    run(
        Path(sys.argv[2]),
        8 if mode == "eight" else 6,
        MODELS if mode == "eight" else MODELS[:1],
        record,
        mode == "smoke",
    )
