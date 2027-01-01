"""Matched CUDA replay of the original controller and the prototype adapter."""

import gc
import gzip
import json
import os
import time
from contextlib import closing
from pathlib import Path
from prototype.gq4 import adapter
from . import joint_live as old, joint_live_audit as audit
from .dev_replay import require, digest, DEV

p, s, w = old.p, old.s, old.w
DEST = p.ROOT.parent / "proto01/live"
ENGINE = DEST.parent / "engine/proto_gate"
ARMS = ("proof4", "veto4", "fast3", "fast4")


def schedule(i, phase):
    j = i % 4
    a = ARMS[j:] + ARMS[:j]
    return a[::-1] if phase else a


def resolve(row, legal):
    if row["mode"] in ARMS[:2]:
        return audit.resolve(row, legal)
    require(row["mode"] in ARMS[2:], "arm")
    if row["call"] is None or row["mode"] == "fast3":
        return audit.resolve(dict(row, mode="proof4"), legal)
    q = row["call"]["response"]
    a0 = q["chosen_idx"]
    t = row["proof"]["bounds"]
    require(
        legal == [a for a, _, _ in t]
        and w.select("proof4", t) is None
        and a0 == row["first"]
        and a0 in legal,
        "root",
    )
    values = {a: (lo, hi) for a, lo, hi in t}
    v = dict(q["visit_probs"])
    j = 0
    chosen = a0
    for a in [a0] + sorted(
        (x for x in legal if x != a0), key=lambda x: (-v.get(x, 0), x)
    ):
        lo, hi = values[a]
        if hi == -1:
            continue
        if lo >= 0:
            chosen = a
            break
        require(j < len(row["probes"]), "short")
        b, n, z = row["probes"][j]
        require(a == b and n > 0 and z, "probe")
        j += 1
        if max(u[1] for u in z) < 1:
            chosen = a
            break
    require(j == len(row["probes"]), "overrun")
    return chosen


def faststream(sess, side, lane, cases, mode, phase, gate):
    gs = (sess.rc_gs, sess.ref_gs)[side]
    for i in range(2):
        q = s.d.request(lane, [], s.d.A, 98000 + i, True, "virtual")
        q["virtual_clock_blocks"] = 1
        require("error" not in s.gpu.one(sess, side, q)["response"], "warm")
    seq = cases[::-1] if phase else cases
    reqs = [
        dict(
            s.d.request(lane, x["moves"], s.d.A, x["seed"], True, "wall"),
            budget_us=4000,
        )
        for x in seq
    ]
    rows = []
    t0 = time.monotonic_ns()
    for j, (x, req) in enumerate(zip(seq, reqs, strict=True)):
        wait = t0 + j * w.PERIOD - time.monotonic_ns()
        if wait > 0:
            time.sleep(wait / 1e9)
        b = time.monotonic_ns() - t0
        count = len(gs.batch_sizes)
        got = None
        h = None

        def search():
            nonlocal got, h
            got = s.gpu.one(sess, side, req)
            h = time.monotonic_ns() - t0
            q = got["response"]
            return q["chosen_idx"], q["visit_probs"]

        r = gate.choose(lane, x["moves"], search, veto=mode == "fast4")
        c = time.monotonic_ns() - t0
        rows.append(
            dict(
                i=x["i"],
                j=j,
                phase=phase,
                mode=mode,
                b=b,
                h=c if h is None else h,
                c=c,
                action=r.action,
                first=r.first,
                probes=r.probes,
                proof=r.proof,
                dispatch=len(gs.batch_sizes) - count,
                call=got,
            )
        )
    return rows


def main():
    from .worker_v13 import load_checkpoint_file
    import torch

    require(not s.HOST and torch.cuda.is_available(), "CUDA")
    torch.set_num_threads(1)
    panels = p.old.load(), p.load()
    inv = s.d.load_assets()
    exe = Path(os.environ["BIN"])
    ref = p.old.ROOT / "cost/proof1/future_cost_gate"
    require(
        digest(exe) == s.BASE
        and digest(ref) == json.loads((p.REPORT / "WALL.json").read_text())["proof"],
        "binary",
    )
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        protocol=digest(DEST / "protocol.txt"),
        extension=digest(Path(old.ext.__file__)),
        device=s.device(),
        gate=digest(ENGINE),
        adapter=digest(Path(adapter.__file__)),
        logs={},
    )
    with adapter.Gate(ENGINE) as gate, adapter.Gate(ref) as legacy:
        for mi, model in enumerate(p.MODELS):
            shared = load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[model])
            for li, k in enumerate(p.LANES):
                with closing(s.session(k, model, shared, inv, exe, exe)) as sess:
                    for gs in (sess.rc_gs, sess.ref_gs):
                        gs.worker = s.Meter(gs.worker)
                    for pi in (0, 1) if (mi + li) % 2 == 0 else (1, 0):
                        file = DEST / f"{w.PANELS[pi]}-{model}-{k}.jsonl.gz"
                        rows = []
                        for phase in (0, 1):
                            side = (phase + li + mi + pi) % 2
                            for arm in schedule(mi + li + pi, phase):
                                args = (sess, side, k, panels[pi][k], arm, phase)
                                rows.extend(
                                    old.runstream(*args, legacy.proc)
                                    if arm in ARMS[:2]
                                    else faststream(*args, gate)
                                )
                        with gzip.open(file, "xt", compresslevel=2) as log:
                            for row in rows:
                                log.write(s.d.encode(row) + "\n")
                        report["logs"][file.name] = dict(
                            raw=digest(file),
                            model=sess.ckpt_sha,
                            observer=sess.obs_sha,
                            count=len(rows),
                        )
                        print(file.name, flush=True)
                del sess
                gc.collect()
            del shared
    (DEST / "measure.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
