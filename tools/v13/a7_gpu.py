"""Restart and throughput probes on disposable copies only. Full C3 no-proof ablation."""

from contextlib import closing
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import os
import signal
import subprocess
import sys
import statistics
import torch
from .a7_mix import D, l, a, q, d, f, loadnet, observe
from .a7_study import C2, C3, ROOT, read
from .dev_replay import require, digest, fingerprint

OUT = ROOT / "gpu"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def profile(rows, bsize):
    torch.manual_seed(4109201)
    net, _ = loadnet(C2 / "model.pt")
    opt = torch.optim.AdamW(net.parameters(), lr=l.LR)
    opt.load_state_dict(load(C2 / "resume.pt")["optimizer"])
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(1 + 2048 // bsize):
        torch.cuda.synchronize()
        start = perf_counter()
        batch = l.build_batch(rows[i * bsize : (i + 1) * bsize])
        logits, v, *_ = net(batch)
        ce, mse = f.loss_terms(logits, batch, v)
        loss = (ce + mse).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    return dict(
        batch=bsize,
        seconds=times,
        warm_samples_per_second=bsize / statistics.median(times[1:]),
        allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )


def one(mode, inject=False):
    torch.set_num_threads(1)
    a.c.tr.configure()
    folder = OUT / mode
    folder.mkdir(exist_ok=True)
    natural = read(D / "M3.gz")
    proof = read(d.DST / "data.gz")["train"]
    original = d.train

    def step(net, b, order, optimizer):
        if inject and mode == "before":
            os.kill(os.getpid(), signal.SIGKILL)
        result = original(net, b, order, optimizer)
        torch.cuda.synchronize()
        if inject and mode == "after":
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    with patch.object(d, "train", step):
        info = q.optimize(
            folder, natural, proof, C2 / "model.pt", C2 / "resume.pt", 3, l
        )
    require(info["candidate"] == digest(D / "M3/model.pt"), "weight replay")
    state = load(folder / "resume.pt")
    saved = load(D / "M3/resume.pt")
    for key in ("cpu", "cuda", "order"):
        require(torch.equal(state[key], saved[key]), "rng drift")
    require(
        state["optimizer"]["param_groups"] == saved["optimizer"]["param_groups"],
        "optimizer params",
    )
    for i, v in state["optimizer"]["state"].items():
        for k, t in v.items():
            require(
                torch.equal(t, saved["optimizer"]["state"][i][k]), "optimizer drift"
            )
    return info["candidate"]


def ablate():
    games = read(C3 / "games.gz")
    ops = read(C3 / "roster.json")["train"]
    natural = []
    with closing(l.PlanesEncoder(q.wire())) as enc:
        for g in games[:32]:
            natural.extend(f.rows_for(g, ops[g["index"]], enc, l))
    proof = read(d.DST / "data.gz")["train"]
    state = load(C3 / "resume.pt")
    ids = iter(state["order"].split(l.BATCH_SZ))

    def off(net, b, order, optimizer):
        # Preserve positions, permutation, batch size, denominator and Adam momentum.
        net.train()
        use = (next(ids) < len(natural)).to(device="cuda", dtype=torch.float)
        logits, v, *_ = net(b)
        ce, mse = f.loss_terms(logits, b, v)
        loss = (use * (b["policy"] * ce + mse)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return [loss.item()]

    folder = OUT / "off"
    folder.mkdir(exist_ok=True)
    with patch.object(d, "train", off):
        fit = q.optimize(
            folder, natural, proof, C2 / "model.pt", C2 / "resume.pt", 3, l
        )
    require(fit["order"] == fingerprint(state["order"].tolist()), "order")
    net, _ = loadnet(folder / "model.pt")
    assess = observe(net, read(ROOT / "pairs.gz"), read(D / "quiet.gz"))
    del net

    # Same first 2048 records per measured pass, repeated warmup prefix.
    def trial(n):
        seq = natural[:n] + natural[:2048]
        return profile(seq, n)

    measurements = [trial(n) for n in (32, 64, 128, 256, 256, 128, 64, 32)]
    return dict(fit=fit, assess=assess, benchmark=measurements)


def main():
    OUT.mkdir(exist_ok=True)
    cases = {}
    if len(sys.argv) > 1 and sys.argv[1] in ("before", "after"):
        torch.cuda.set_per_process_memory_fraction(0.38)
        one(sys.argv[1], inject=True)
        raise RuntimeError("missed fault")
    for mode in ("before", "after"):
        proc = subprocess.run([sys.executable, "-B", "-m", "tools.v13.a7_gpu", mode])
        require(proc.returncode == -signal.SIGKILL, "wrong exit")
        require(not (OUT / mode / "model.pt").exists(), "orphan weight")
        cases[mode] = dict(returncode=proc.returncode, replay=one(mode))
        print(mode, cases[mode], flush=True)
    out = dict(fault=cases, source=digest(Path(__file__)), **ablate())
    (OUT / "gpu.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
