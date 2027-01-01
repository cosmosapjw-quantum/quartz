"""Full midgame replay paying the proof before deciding whether to call the Reader."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import future_mid as m, future_search as s, future_cost_gate as gate
from .future_follow import read
from .dev_replay import digest, require


def decide(bounds, keep_losses):
    action = gate.choose(bounds)
    if keep_losses and max(h for a, lo, h in bounds) == -1:
        return None
    return action


def run(dest):
    import torch

    dev = s.device()
    from .worker_v13 import load_checkpoint_file

    torch.set_num_threads(1)
    panel = m.load()
    base = Path(os.environ["BIN"])
    inv = s.d.load_assets()
    proof = m.ROOT / "cost/proof1/future_cost_gate"
    mid = json.loads((m.REPORT / "COST_MID.json").read_text())
    require(
        digest(proof) == mid["gate"]
        and digest(base) == s.BASE
        and (s.HOST or torch.cuda.is_available()),
        "build",
    )
    result = dict(
        **s.d.DEV,
        source=digest(Path(__file__)),
        proof=digest(proof),
        panel=digest(m.REPORT / "COST_MID.json"),
        design=digest(m.REPORT / "ROUTE.md"),
        device=dev,
        logs={},
    )
    dest.mkdir()
    with subprocess.Popen(
        [str(proof)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for model in m.MODELS:
                shared = load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[model])
                for k, rows in panel.items():
                    roots = read("roots", model, k)
                    logfile = dest / f"{model}-{k}.jsonl"
                    with (
                        closing(s.session(k, model, shared, inv, base, base)) as sess,
                        logfile.open("x") as log,
                    ):
                        sess.ref_gs.worker = s.Trace(sess.ref_gs.worker)
                        for x, r, z in zip(rows, roots, mid["lanes"][k], strict=True):
                            require(x["orbit"] == z["orbit"], "identity")
                            for mode in (
                                ("native", "all", "preserve")
                                if x["i"] % 2
                                else ("preserve", "all", "native")
                            ):
                                before = len(sess.ref_gs.batch_sizes)
                                action = None
                                nodes = 0
                                t = time.monotonic_ns()
                                if mode != "native":
                                    print(k, *x["moves"], file=proc.stdin, flush=True)
                                    player, nodes, ns, bounds = json.loads(
                                        proc.stdout.readline()
                                    )
                                    action = decide(bounds, mode == "preserve")
                                split = time.monotonic_ns()
                                got = (
                                    s.measure(sess, k, x, 10)
                                    if action is None
                                    else None
                                )
                                finish = time.monotonic_ns()
                                if mode != "native":
                                    require(
                                        z["bounds"] == bounds
                                        and z["nodes"] == nodes
                                        and player == x["player"],
                                        "proof drift",
                                    )
                                calls = len(sess.ref_gs.batch_sizes) - before
                                if got is None:
                                    require(
                                        calls == 0 and action == z["chosen_idx"], "skip"
                                    )
                                else:
                                    require(
                                        calls == len(got["work"]["requests"]) > 0
                                        and all(
                                            got[key] == r["end"]["10"][key]
                                            for key in ("work", "actual", "keys")
                                        ),
                                        "unchanged fallback",
                                    )
                                    action = got["actual"]["chosen_idx"]
                                log.write(
                                    s.d.encode(
                                        dict(
                                            i=x["i"],
                                            mode=mode,
                                            action=action,
                                            nodes=nodes,
                                            proof_ns=(split - t if nodes else 0),
                                            elapsed=finish - t,
                                            calls=calls,
                                            rows=got["work"]["real_rows"] if got else 0,
                                            slots=got["work"]["slots"] if got else 0,
                                        )
                                    )
                                    + "\n"
                                )
                    result["logs"][logfile.name] = digest(logfile)
                    print(logfile.name, flush=True)
                del shared
        finally:
            proc.stdin.close()
    require(proc.returncode == 0, "proof process")
    (dest / "ROUTED.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
