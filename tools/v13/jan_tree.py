"""Live post-defence Rust roots on the six-empty panel. Separate control and adjudication."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json
import os
import socket
import tempfile
import time
from . import dev_replay as d, deep_tree as t, deep_tree_online as o, jan_rank as j
from .deep_transfer import LANES, eligible
from .dev_equal import Meter

ROOT = d.OUT / "jan01"
BASE = d.OUT / "deeper/guard-build/release/mcts_demo"
PANEL = ROOT / "panel/six/panel.jsonl"
PANEL_SHA = "087ccc9efe2aa1425410dfd589f2c99d7051c7cb9f0f9f2efe3e6d7880a138ce"
OLD = "32242d4bb8fe2999ea631a67bcd1019d4ccc8d926cf2e6c1f1415963596458c2"


def inputs():
    d.require(d.digest(PANEL) == PANEL_SHA, "geometry")
    rows = {k: [] for k in LANES}
    for r in map(json.loads, PANEL.read_text().splitlines()):
        k = r["lane"]
        # Strip values, node counts and exact action outcomes.
        rows[k].append(
            dict(
                i=len(rows[k]),
                moves=r["moves"],
                legal=r["legal"],
                seed=4101000 + 1000 * LANES.index(k) + len(rows[k]),
            )
        )
    return rows


def measure(s, lane, r, blocks, pool=None, listener=None, policy=None):
    ref = policy is None
    srv, gs = (s.ref_srv, s.ref_gs) if ref else (s.rc_srv, s.rc_gs)
    s._reset_game(srv)
    req = d.request(lane, r["moves"], d.A, r["seed"], True, "virtual")
    req["virtual_clock_blocks"] = blocks
    if ref:
        got = t.measure(srv, gs, req)
        evidence = {}
    else:
        fut = pool.submit(t.measure, srv, gs, req)
        with listener.accept()[0] as channel:
            channel.settimeout(4)
            with channel.makefile("rb") as f:
                prefix = json.loads(f.readline(65536))
            t.verify_prefix(prefix, r)
            m = dict(moves=r["moves"], legal=r["legal"], short=prefix)
            start = time.perf_counter_ns()
            w = policy.decide(m)
            elapsed = time.perf_counter_ns() - start
            channel.sendall(b"1" if w["buy"] else b"0")
        got = fut.result()
        policy.finish(w, m, got["response"]["chosen_idx"])
        evidence = dict(ticket=w, short=prefix, decision_ns=elapsed)
    z = got["response"]
    d.require(
        z["controller_mode"] == d.A
        and z["clock"] == "virtual"
        and z["chosen_idx"] in r["legal"]
        and z["observer_sha256"] == s.obs_sha
        and z["evaluator_sha256"] == s.ckpt_sha
        and z["gpu_blocks"] > 0,
        "source",
    )
    return dict(
        **evidence,
        actual=dict(
            work=got["work"], rtt_ns=got["rtt_ns"], **{k: z[k] for k in t.FIELDS}
        ),
    )


def run_lane(sess, listener, pool, k, rows, cal, log):
    # Only short, unextended results determine the complete eligibility vector.
    group = []
    for r in rows:
        z = measure(sess, k, r, 2)["actual"]
        t.log(log, dict(kind="short", lane=k, i=r["i"], actual=z))
        if eligible(z):
            group.append((r, z))
    n = len(group) // 2 * 2
    d.require(n > 0, "empty lane")
    policies = {m: j.Allocator(m, n, cal) for m in j.MODES}
    for i, (r, pre) in enumerate(group[:n]):
        for a in range(len(j.MODES)):
            m = j.MODES[(a + i) % len(j.MODES)]
            z = measure(sess, k, r, 10, pool, listener, policies[m])
            t.log(log, dict(kind=m, lane=k, i=r["i"], **z))
            d.require(t.same(z["short"], pre), "prefix drift " + str((k, i, m)))
    # No long reference exists while allocation decisions are pending.
    for r, _ in group[:n]:
        z = measure(sess, k, r, 10)["actual"]
        t.log(log, dict(kind="long", lane=k, i=r["i"], actual=z))
        d.require(z["blocks"] == 10 and z["sims_total"] == 160, "incomplete suffix")
    return n


def main():
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    exe = Path(os.environ["BIN"])
    binary = d.digest(exe)
    d.require(
        binary == (ROOT / "tree/binary.sha256").read_text().split()[0]
        and d.digest(BASE) == OLD
        and not any(
            os.getenv(q) for q in ("QUARTZ_TREE_PROBE", "QUARTZ_DEV_CERTIFIED_DEFENSE")
        ),
        "binary",
    )
    inv = d.load_assets()
    lanes = inputs()
    cal = j.training()
    model = d.MODELS["Gen2-174"]
    shared = load_checkpoint_file(d.ASSETS / "models" / model)
    out = Path(tempfile.mkdtemp(dir=ROOT / "tree"))
    print(out, flush=True)
    manifest = dict(
        **d.DEV,
        source=d.digest(Path(__file__)),
        policy=d.digest(Path(j.__file__)),
        base=OLD,
        binary=binary,
        calibration=j.v.RAW,
        panel=PANEL_SHA,
        device=torch.cuda.get_device_name(),
        checkpoint=inv["models"][model],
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
            path = out / (k + ".jsonl")
            with (
                closing(
                    PairedArenaSession(
                        lane=k,
                        rc_bin=exe,
                        ref_bin=BASE,
                        ref_protocol="v13",
                        ckpt_path=d.ASSETS / "models" / model,
                        obs_path=d.ASSETS / "observers" / obs,
                        shared_model=shared,
                        warmup_requests=0,
                        rc_env={"QUARTZ_TREE_PROBE": sock},
                    )
                ) as sess,
                path.open("x") as log,
            ):
                d.require(
                    sess.ckpt_sha == manifest["checkpoint"]
                    and sess.obs_sha == inv["observers"][obs],
                    "weights",
                )
                for gs in (sess.rc_gs, sess.ref_gs):
                    gs.worker = Meter(gs.worker)
                n = run_lane(sess, listener, pool, k, lanes[k], cal, log)
                print(k, n, flush=True)
            manifest["lanes"][k] = dict(
                n=n, observer=inv["observers"][obs], raw=d.digest(path)
            )
    manifest["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
