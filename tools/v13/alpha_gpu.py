"""End-to-end CUDA graph reader timing, using fixed identical payloads."""

import gzip
import json
import os
from pathlib import Path
from time import monotonic_ns
import numpy as np
import torch
from .alpha_runtime import network, probe, FAMILY
from .alpha_play_plan import read, PLAN, FIT, DOC
from .alpha_bench import summarize
from .dev_replay import DEV, digest, require
from .worker_v13 import Worker170, DEFAULT_BATCH_TIERS_173


def compare(a, b, rows):
    require(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "finite shape",
    )
    err = float(np.max(np.abs(a - b)))
    require(err <= 1e-5, "prediction")
    for i, r in enumerate(rows):
        k = len(r["legal"])
        require(
            np.array_equal(
                a[i, 1 : k + 1].argsort(kind="stable"),
                b[i, 1 : k + 1].argsort(kind="stable"),
            ),
            "rank",
        )
    return err, a.tobytes() == b.tobytes()


@torch.inference_mode()
def main():
    root = Path(os.environ["V2"]) / "reader"
    exe = Path(os.environ["D_BUILD"]) / "native/release/mcts_demo"
    log = root / "timing.jsonl.gz"
    cells = []
    with gzip.open(log, "wt") as f:
        for game in FAMILY:
            states = [
                probe(exe, game, h)
                for h in [[]] + [r["indices"] for r in read(PLAN)["ops"][game]]
            ]
            for j, model in enumerate(["OO", "CC", "PR"]):
                w = FIT / f"4109201-{model}.pt"
                engines = [
                    Worker170(
                        network(w, fast),
                        game,
                        states[0],
                        batch_tiers=DEFAULT_BATCH_TIERS_173,
                    )
                    for fast in [False, True]
                ]
                for n in DEFAULT_BATCH_TIERS_173:
                    times = [[], []]
                    exact = True
                    err = 0.0
                    for e in engines:
                        e.run_rows([states[0]] * n)
                    for phase in [0, 1]:
                        for i in range(12):
                            batch = [states[(i + m) % 4] for m in range(n)]
                            outputs = {}
                            for k in [(phase + i + j) % 2, (phase + i + j + 1) % 2]:
                                t = monotonic_ns()
                                outputs[k], _, _ = engines[k].run_rows(batch)
                                times[k].append(monotonic_ns() - t)
                            d, equal = compare(outputs[0], outputs[1], batch)
                            err = max(err, d)
                            exact &= equal
                            print(
                                json.dumps(
                                    [
                                        game,
                                        model,
                                        n,
                                        phase,
                                        i,
                                        *[v[-1] for v in times],
                                        d,
                                        equal,
                                    ]
                                ),
                                file=f,
                            )
                    cells.append(
                        dict(
                            game=game,
                            model=model,
                            n=n,
                            sha=digest(w),
                            max_abs=err,
                            exact=exact,
                            full=summarize(times[0]),
                            fast=summarize(times[1]),
                        )
                    )
                del engines, e
            print(game, len(cells), flush=True)
    out = dict(
        **DEV,
        cells=cells,
        peak=torch.cuda.max_memory_reserved(),
        source=digest(Path(__file__)),
        code=digest(Path(__file__).with_name("alpha_reader.py")),
        engine=digest(exe),
        raw=digest(log),
        protocol=digest(DOC / "GPU_PROTOCOL.md"),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    for k in ("full", "fast"):
        out[k] = sum(x[k]["sum"] for x in cells)
    print(
        out["full"],
        out["fast"],
        max(x["max_abs"] for x in cells),
        sum(x["exact"] for x in cells),
    )
    (root / "GPU.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
