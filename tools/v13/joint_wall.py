"""Fixed-stream CUDA deadline study. All work after admission is timed."""

from contextlib import closing
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from . import joint_panel as p, future_search as s, future_route as fr
from .dev_replay import require, digest, DEV

ARMS = ("native", "pace", "slack", "proof8", "proof4", "joint", "keep")
PROOFS = ARMS[3:]
D = 8_000_000
PERIOD = 4_000_000
CUT = (p.N - 1) * PERIOD + D
PANELS = ("previous", "fresh")


def allowance(arm, elapsed):
    require(arm in ARMS and elapsed >= 0, "schedule")
    if arm in ("native", "proof8"):
        return D // 1000
    if arm in ("pace", "proof4"):
        return PERIOD // 1000
    return max(PERIOD, D - elapsed) // 1000


def select(arm, bounds):
    require(arm in PROOFS, "unexpected proof")
    return fr.decide(bounds, arm == "keep")


def order(j, phase):
    j %= len(ARMS)
    arms = ARMS[j:] + ARMS[:j]
    return arms[::-1] if phase else arms


def query(proc, lane, x):
    print(lane, *x["moves"], file=proc.stdin, flush=True)
    player, nodes, ns, bounds = json.loads(proc.stdout.readline())
    require(
        x["player"] == player and [a for a, _, _ in bounds] == x["legal"], "rule/side"
    )
    return dict(nodes=nodes, ns=ns, bounds=bounds)


def trial(sess, proc, side, lane, cases, arm, phase):
    gs = (sess.rc_gs, sess.ref_gs)[side]
    seq = cases[::-1] if phase else cases
    requests = [
        s.d.request(lane, x["moves"], s.d.A, x["seed"], True, "wall") for x in seq
    ]
    out = []
    t0 = time.monotonic_ns()
    for j, (x, req) in enumerate(zip(seq, requests, strict=True)):
        due = j * PERIOD
        left = t0 + due - time.monotonic_ns()
        if left > 0:
            time.sleep(left / 1e9)
        start = time.monotonic_ns() - t0
        before = len(gs.batch_sizes)
        certificate = query(proc, lane, x) if arm in PROOFS else None
        choice = select(arm, certificate["bounds"]) if certificate else None
        split = time.monotonic_ns() - t0
        if choice is None:
            req["budget_us"] = allowance(arm, split - due)
            got = s.gpu.one(sess, side, req)
            z = got["response"]
            require("error" not in z, str(z.get("error")))
            choice = z["chosen_idx"]
        else:
            got = None
        finish = time.monotonic_ns() - t0
        out.append(
            dict(
                j=j,
                i=x["i"],
                seed=x["seed"],
                arm=arm,
                phase=phase,
                side=side,
                start=start,
                split=split,
                finish=finish,
                action=choice,
                dispatches=len(gs.batch_sizes) - before,
                proof=certificate,
                call=got,
            )
        )
    for x, req, z in zip(seq, requests, out, strict=True):
        require(z["action"] in x["legal"], "move")
        call = z["call"]
        if call is None:
            require(z["dispatches"] == 0, "leaked work")
        else:
            q = call["response"]
            require(
                q["clock"] == "wall"
                and q["budget_scope"] == "request"
                and q["budget_us"] == req["budget_us"]
                and q["controller_mode"] == s.d.A
                and q["evaluator_sha256"] == sess.ckpt_sha
                and q["observer_sha256"] == sess.obs_sha
                and len(call["work"]["requests"]) == z["dispatches"],
                "identity",
            )
    return out


def execute(dest):
    import torch
    from .worker_v13 import load_checkpoint_file

    require(
        not s.HOST
        and torch.cuda.is_available()
        and not any(k.startswith(("Q170", "QUARTZ")) for k in os.environ),
        "device",
    )
    torch.set_num_threads(1)
    exe = Path(os.environ["BIN"])
    gate = p.old.ROOT / "cost/proof1/future_cost_gate"
    require(
        digest(exe) == s.BASE
        and digest(gate)
        == json.loads((p.old.REPORT / "COST_MID.json").read_text())["gate"],
        "binary",
    )
    panels = [p.old.load(), p.load()]
    inv = s.d.load_assets()
    dest.mkdir()
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        protocol=digest(p.REPORT / "DESIGN.md"),
        device=s.device(),
        torch=torch.__version__,
        binary=digest(exe),
        proof=digest(gate),
        panels=[digest(m.REPORT / "PANEL.json") for m in (p.old, p)],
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
                            panel = panels[pi]
                            file = dest / f"{PANELS[pi]}-{model}-{k}.jsonl.gz"
                            rows = []
                            for phase in (0, 1):
                                side = (phase + li + mi + pi) % 2
                                for arm in order(10 * pi + 5 * mi + li, phase):
                                    for w in range(2):
                                        req = s.d.request(
                                            k, [], s.d.A, 98000 + w, True, "virtual"
                                        )
                                        req["virtual_clock_blocks"] = 1
                                        require(
                                            "error"
                                            not in s.gpu.one(sess, side, req)[
                                                "response"
                                            ],
                                            "warmup",
                                        )
                                    rows.extend(
                                        trial(sess, proc, side, k, panel[k], arm, phase)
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
                            print(
                                file.name,
                                len(rows),
                                torch.cuda.max_memory_reserved() / 2**20,
                                flush=True,
                            )
                    del sess
                    gc.collect()
                del shared
        finally:
            proc.stdin.close()
    require(proc.returncode == 0, "certificate runner")
    report["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "WALL.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
