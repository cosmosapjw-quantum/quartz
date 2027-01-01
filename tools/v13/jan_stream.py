"""One arrival at a time. Independent controls are generated only after live decisions."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json
import os
import select
import socket
import tempfile
import time
from . import jan_replica as a
from .jan_tree import d, t, j, o, Meter, BASE, OLD, ROOT, LANES

M = (*j.MODES, "likelihood")
SIZE = 128
PLAN = "078bfd348b4a7e62d2c26fd46ae201b55637b05928b89daff4121010ef46401b"
PANEL = ROOT / "eight/new/panel.jsonl"


def wait_channel(listener, job):
    # Worker may return automatically before the two-block decision point.
    while True:
        if select.select([listener], [], [], 0.001)[0]:
            return listener.accept()[0]
        if job.done():
            return None


def play(sess, lane, r, pool, listener, policy):
    srv, gs = sess.rc_srv, sess.rc_gs
    sess._reset_game(srv)
    req = d.request(lane, r["moves"], d.A, r["seed"], True, "virtual")
    job = pool.submit(t.measure, srv, gs, req)
    channel = wait_channel(listener, job)
    trace = {}
    if channel is not None:
        with channel:
            channel.settimeout(4)
            with channel.makefile("rb") as f:
                prefix = json.loads(f.readline(65536))
            t.verify_prefix(prefix, r)
            current = dict(moves=r["moves"], legal=r["legal"], short=prefix)
            start = time.perf_counter_ns()
            w = policy.decide(current)
            trace.update(
                decision_ns=time.perf_counter_ns() - start, ticket=w, short=prefix
            )
            channel.sendall(b"1" if w["buy"] else b"0")
    got = job.result()
    z = got["response"]
    d.require(
        z["controller_mode"] == d.A
        and z["clock"] == "virtual"
        and z["chosen_idx"] in r["legal"]
        and z["observer_sha256"] == sess.obs_sha
        and z["evaluator_sha256"] == sess.ckpt_sha
        and z["gpu_blocks"] > 0,
        "unexpected provenance",
    )
    if channel is None:
        d.require(z["blocks"] < 2 and z["early_stopped"], "missing rendezvous")
    else:
        policy.finish(w, current, z["chosen_idx"])
        d.require(z["sims_total"] == (160 if w["buy"] else 32), "simulation count")
    return dict(
        **trace,
        actual=dict(
            work=got["work"], rtt_ns=got["rtt_ns"], **{k: z[k] for k in t.FIELDS}
        ),
    )


def arrivals(lane):
    i = 0
    with PANEL.open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["lane"] == lane:
                yield dict(
                    i=i,
                    moves=r["moves"],
                    legal=r["legal"],
                    seed=4201000 + 1000 * LANES.index(lane) + i,
                )
                i += 1


def run_lane(sess, listener, pool, lane, cal, log):
    policies = {
        m: a.Likelihood(SIZE, cal) if m == "likelihood" else j.Allocator(m, SIZE, cal)
        for m in M
    }
    pending = []
    for r in arrivals(lane):
        rows = {}
        for k in range(len(M)):
            m = M[(r["i"] + k) % len(M)]
            rows[m] = play(sess, lane, r, pool, listener, policies[m])
            t.log(log, dict(kind=m, lane=lane, i=r["i"], **rows[m]))
        d.require(len({p.i for p in policies.values()}) == 1, "eligibility drift")
        pending.append((r, rows))
        if policies[M[0]].i == SIZE:
            break
    # Offline adjudication starts after closing the last arrival for this lane.
    for r, rows in pending:
        pre = gref(sess, lane, r, 2, log)
        extended = "ticket" in rows[M[0]]
        d.require(extended == a.g.eligible(pre), "eligibility")
        long = gref(sess, lane, r, 10, log) if extended else None
        for row in rows.values():
            if extended:
                d.require(t.same(row["short"], pre), "prefix")
            target = long if extended and row["ticket"]["buy"] else pre
            d.require(
                t.same(row["actual"], target)
                and row["actual"]["work"] == target["work"],
                "outcome",
            )
    return dict(
        arrivals=len(pending),
        eligible=policies[M[0]].i,
        remaining={k: p.b for k, p in policies.items()},
    )


def gref(sess, lane, r, b, log):
    z = a.g.measure(sess, lane, r, b)["actual"]
    t.log(log, dict(kind="long" if b == 10 else "short", lane=lane, i=r["i"], actual=z))
    return z


def main():
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    exe = Path(os.environ["BIN"])
    inv = d.load_assets()
    cal = j.training()
    d.require(
        d.digest(exe) == (ROOT / "tree/binary.sha256").read_text().split()[0]
        and d.digest(BASE) == OLD
        and d.digest(ROOT / "stream/fixed.md") == PLAN,
        "drift",
    )
    d.require(
        d.digest(PANEL)
        == json.loads(PANEL.with_name("origin.json").read_text())["panel"],
        "wrong panel",
    )
    for model in a.MODELS:
        path = d.MODELS[model]
        shared = load_checkpoint_file(d.ASSETS / "models" / path)
        out = Path(tempfile.mkdtemp(prefix=model + "-", dir=ROOT / "stream"))
        print(out, flush=True)
        manifest = dict(
            **d.DEV,
            source=d.digest(Path(__file__)),
            policy=d.digest(Path(j.__file__)),
            base=OLD,
            binary=d.digest(exe),
            plan=PLAN,
            calibration=j.v.RAW,
            panel=d.digest(PANEL),
            device=torch.cuda.get_device_name(),
            checkpoint=inv["models"][path],
            model=model,
            lanes={},
        )
        with (
            tempfile.TemporaryDirectory() as td,
            socket.socket(socket.AF_UNIX) as listener,
            ThreadPoolExecutor(1) as pool,
        ):
            sock = str(Path(td) / "live")
            o.bind_serial(listener, sock)
            for k in LANES:
                obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
                p = out / (k + ".jsonl")
                with (
                    closing(
                        PairedArenaSession(
                            lane=k,
                            rc_bin=exe,
                            ref_bin=BASE,
                            ref_protocol="v13",
                            ckpt_path=d.ASSETS / "models" / path,
                            obs_path=d.ASSETS / "observers" / obs,
                            shared_model=shared,
                            warmup_requests=0,
                            rc_env={"QUARTZ_TREE_PROBE": sock},
                        )
                    ) as sess,
                    p.open("x") as log,
                ):
                    d.require(
                        sess.ckpt_sha == manifest["checkpoint"]
                        and sess.obs_sha == inv["observers"][obs],
                        "checkpoint",
                    )
                    for gs in (sess.rc_gs, sess.ref_gs):
                        gs.worker = Meter(gs.worker)
                    counts = run_lane(sess, listener, pool, k, cal, log)
                    print(k, counts, flush=True)
                manifest["lanes"][k] = dict(
                    **counts, observer=inv["observers"][obs], raw=d.digest(p)
                )
        manifest["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        del shared


if __name__ == "__main__":
    main()
