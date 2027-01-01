"""Pay for selective post-search refutation on the same single server."""

from contextlib import closing
import json
import gc
import gzip
import time
import os
import subprocess
from pathlib import Path
from . import (
    joint_extension as ext,
    joint_wall as w,
    joint_panel as p,
    future_search as s,
)
from .dev_replay import DEV, digest, require


def sequence(index, phase):
    return ("proof4", "veto4") if (index + phase) % 2 == 0 else ("veto4", "proof4")


def bill(j, b, h, c, prior):
    require(max(j * 4_000_000, prior) <= b <= h <= c, "arrival")
    return c <= j * 4_000_000 + 8_000_000, c <= 388_000_000


def runstream(sess, side, lane, cases, mode, phase, proc):
    gs = (sess.rc_gs, sess.ref_gs)[side]
    for i in range(2):
        warm = s.d.request(lane, [], s.d.A, 98000 + i, True, "virtual")
        warm["virtual_clock_blocks"] = 1
        require("error" not in s.gpu.one(sess, side, warm)["response"], "warmup")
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
        left = t0 + j * w.PERIOD - time.monotonic_ns()
        if left > 0:
            time.sleep(left / 1e9)
        b = time.monotonic_ns() - t0
        count = len(gs.batch_sizes)
        proof = w.query(proc, lane, x)
        selected = w.select("proof4", proof["bounds"])
        got = None
        if selected is None:
            got = s.gpu.one(sess, side, req)
            selected = got["response"]["chosen_idx"]
        first = selected
        h = time.monotonic_ns() - t0
        probes = []
        if mode == "veto4" and got is not None:

            def refuted(a):
                print(lane, *x["moves"], a, file=proc.stdin, flush=True)
                who, n, ns, z = json.loads(proc.stdout.readline())
                require(who == -x["player"] and z and n > 0, "reply")
                probes.append([a, n, z])
                return any(lo == 1 for _, lo, _ in z)

            selected, _ = ext.propose(
                first, x["legal"], got["response"]["visit_probs"], refuted
            )
        c = time.monotonic_ns() - t0
        rows.append(
            dict(
                i=x["i"],
                j=j,
                phase=phase,
                mode=mode,
                b=b,
                h=h,
                c=c,
                action=selected,
                first=first,
                probes=probes,
                proof=proof,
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
    dest = p.ROOT / "live"
    panels = p.old.load(), p.load()
    inv = s.d.load_assets()
    exe = Path(os.environ["BIN"])
    gate = p.old.ROOT / "cost/proof1/future_cost_gate"
    require(
        digest(exe) == s.BASE
        and digest(gate) == json.loads((p.REPORT / "WALL.json").read_text())["proof"],
        "binary",
    )
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        protocol=digest(dest / "protocol.txt"),
        extension=digest(Path(ext.__file__)),
        device=s.device(),
        logs={},
    )
    with subprocess.Popen(
        [str(gate)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for mi, model in enumerate(p.MODELS):
                shared = load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[model])
                for li, k in enumerate(p.LANES):
                    with closing(s.session(k, model, shared, inv, exe, exe)) as sess:
                        for gs in (sess.rc_gs, sess.ref_gs):
                            gs.worker = s.Meter(gs.worker)
                        for pi in (0, 1) if (mi + li) % 2 == 0 else (1, 0):
                            rows = []
                            file = dest / f"{w.PANELS[pi]}-{model}-{k}.jsonl.gz"
                            for phase in (0, 1):
                                side = (phase + li + mi + pi) % 2
                                for arm in sequence(mi + li + pi, phase):
                                    rows.extend(
                                        runstream(
                                            sess,
                                            side,
                                            k,
                                            panels[pi][k],
                                            arm,
                                            phase,
                                            proc,
                                        )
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
        finally:
            proc.stdin.close()
    require(proc.returncode == 0, "worker")
    (dest / "measure.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
