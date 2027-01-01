"""Post-primary follow-up on the disjoint final 64 histories per environment."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
import tempfile
import socket
import sys
from .paid_leaf import (
    d,
    t,
    prev,
    PANEL,
    Trace,
    BASE,
    require,
    inputs,
    LANES,
    MODELS,
    ROOT,
)


def play(sess, pool, listener, lane, r, choice):
    ref = choice is None
    srv, gs = (sess.ref_srv, sess.ref_gs) if ref else (sess.rc_srv, sess.rc_gs)
    sess._reset_game(srv)
    req = d.request(lane, r["moves"], d.A, r["seed"], True, "virtual")
    req["virtual_clock_blocks"] = 3
    job = pool.submit(t.measure, srv, gs, req)
    prefix = None
    if not ref:
        client = prev.wait_channel(listener, job)
        if client is not None:
            with client:
                client.settimeout(5)
                with client.makefile("rb") as f:
                    prefix = json.loads(f.readline(65536))
                t.verify_prefix(prefix, r)
                client.sendall(str(choice).encode())
    got = job.result()
    z = got["response"]
    require(
        z["observer_sha256"] == sess.obs_sha
        and z["evaluator_sha256"] == sess.ckpt_sha
        and z["clock"] == "virtual"
        and z["chosen_idx"] in r["legal"],
        "identity",
    )
    require(
        z["gpu_blocks"]
        == len(got["work"]["requests"])
        == 1 + int(prefix is not None and choice != 0),
        "calls",
    )
    if prefix is not None:
        require(z["sims_total"] == 48, "sims")
    return dict(
        offer=prefix,
        actual={k: z[k] for k in t.FIELDS},
        work=got["work"],
        rtt=got["rtt_ns"],
        **gs.worker.extra,
    )


def audit(rows):
    a, b, c = rows
    require(a["offer"] == b["offer"] == c["offer"], "offer drift")
    if a["offer"] is None:
        for z in (b, c):
            require(
                t.same(a["actual"], z["actual"]) and a["keys"] == z["keys"], "automatic"
            )
        return False
    require(
        a["keys"] == b["keys"][:1] == c["keys"][:1]
        and b["keys"][1] == c["keys"][1][:1],
        "different leaf",
    )
    require(b["work"]["graphs"][-1] == [1, 1] and 1 <= len(c["keys"][1]) <= 12, "batch")
    return True


def record(sess, pool, listener, lane, size, model, log, smoke):
    count = 0
    for r in inputs(size, lane):
        i = r["i"]
        if i < 192:
            continue
        order = [(i + j) % 3 for j in range(3)]
        if (i // 3) % 2:
            order.reverse()
        obs = {k: play(sess, pool, listener, lane, r, k) for k in order}
        rows = [obs[k] for k in range(3)]
        count += audit(rows)
        ref = play(sess, pool, listener, lane, r, None) if i % 8 == 0 else None
        if ref:
            require(
                t.same(ref["actual"], rows[0]["actual"])
                and ref["work"] == rows[0]["work"],
                "ref",
            )
        t.log(log, dict(i=i, order=order, rows=rows, ref=ref))
    return dict(arrivals=i + 1 - 192, offers=count)


def score(dest):
    meta = json.loads((dest / "manifest.json").read_text())
    require(
        meta["source"] == d.digest(Path(__file__))
        and meta["panel"] == d.digest(PANEL[8]),
        "binding",
    )
    paired = json.loads((ROOT / "eight/records/manifest.json").read_text())
    require(paired["panel"] == meta["panel"], "history source")
    result = {}
    for model, x in meta["models"].items():
        lanes = {}
        for k, h in x["lanes"].items():
            require(paired["models"][model]["lanes"][k]["arrivals"] <= 192, "overlap")
            fn = dest / (model + "-" + k + ".jsonl")
            require(d.digest(fn) == h["raw"], "raw")
            records = list(map(json.loads, fn.read_text().splitlines()))
            cases = [
                z
                for z in map(json.loads, PANEL[8].read_text().splitlines())
                if z["lane"] == k
            ]
            require([r["i"] for r in records] == list(range(192, 256)), "support")
            metrics = [
                dict(
                    loss=0,
                    changed=0,
                    better=0,
                    worse=0,
                    calls=0,
                    real=0,
                    slots=0,
                    sims=0,
                )
                for _ in range(3)
            ]
            for r in records:
                audit(r["rows"])
                c = cases[r["i"]]
                v = dict(zip(c["legal"], c["values"], strict=True))
                for idx, z in enumerate(r["rows"]):
                    w = metrics[idx]
                    baseline = r["rows"][0]["actual"]["chosen_idx"]
                    action = z["actual"]["chosen_idx"]
                    w["loss"] += max(v.values()) - v[action]
                    w["changed"] += action != baseline
                    w["better"] += v[action] > v[baseline]
                    w["worse"] += v[action] < v[baseline]
                    w["calls"] += len(z["keys"])
                    w["sims"] += z["actual"]["sims_total"]
                    w["real"] += z["work"]["real_rows"]
                    w["slots"] += z["work"]["slots"]
            lanes[k] = metrics
        total = [
            {j: sum(row[i][j] for row in lanes.values()) for j in metrics[0]}
            for i in range(3)
        ]
        print(model, total)
        result[model] = dict(lanes=lanes, total=total)
    return dict(**d.DEV, meta=meta, arms=["cpu", "leaf", "batch"], results=result)


def run(dest, size, models, fn, smoke=False):
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    exe = Path(os.environ["B2"]) / "burst/target/release/mcts_demo"
    base = Path(os.environ["BIN"])
    require(
        d.digest(base) == BASE
        and d.digest(exe) == (ROOT / "burst/build.sha").read_text().split()[0],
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
    dest = Path(sys.argv[1])
    if not (dest / "manifest.json").exists():
        run(dest, 8, MODELS, record)
    (dest.parent / "summary.json").write_text(json.dumps(score(dest), indent=2) + "\n")
