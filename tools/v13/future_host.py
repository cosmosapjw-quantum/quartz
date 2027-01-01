"""Opt-in, process-local CPU FP32 numerical control for virtual-clock Reader171.

Launch a fresh process with CUDA_VISIBLE_DEVICES='' before install(). Historical
wire field gpu_ns means CPU prediction ns here; graphs are dense CPU batches.
No changes to accelerator APIs, worker source files, or production defaults.
"""

from contextlib import closing
import json
import os
from pathlib import Path
import sys
import time

from .dev_replay import require, digest, DEV

TIERS = (1, 12, 48)
DEVICE = "cpu-fp32"
PINS = {
    "a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca",
    "724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8",
}


def check_tiers(values):
    require(tuple(values) == TIERS, "tiers")


def load_checkpoint_file(path):
    import torch
    from worker171 import DeployReader171

    sha = digest(Path(path))
    require(sha in PINS, "unknown reader")
    obj = torch.load(path, weights_only=True, map_location="cpu")
    net = DeployReader171(int(obj["cfg"].get("moment", 0))).cpu().float()
    net.load_state_dict(obj["model_state_dict"], strict=True)
    net.eval()
    require(
        all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in net.parameters()
        ),
        "host",
    )
    return net, sha, int(sha[:16], 16)


class HostTier:
    def __init__(self, net, lane, probe, width, g):
        import torch
        import model168 as m

        self.net = net
        self.B = width
        self.n = g["N"]
        self.L = 256 if lane == "chess" else self.n + 1
        self.ch, rem = divmod(len(probe["planes"]), self.n)
        require(not rem and 0 < self.ch <= 36, "channels")
        self.lane = lane
        self.meta = m.Q.LANE_META[lane]
        r, c = g["R"], g["C"]
        src = m.spatial_tokens(probe["planes"], self.ch, r, c)
        x = torch.zeros((self.B, self.n, 40), dtype=torch.float32)
        x[:, :, : self.ch] = torch.as_tensor(src[:, : self.ch])
        x[:, :, 36:] = torch.as_tensor(src[:, -4:])
        v = torch.as_tensor(g["G"]).expand(self.B, -1).clone()
        if lane == "go9_cn":
            v[:, 2] = 7.5 / 9
        self.cpu = dict(
            X=x,
            G=v,
            tok_mask=torch.ones((self.B, self.n), dtype=torch.bool),
            M=torch.zeros((self.B, self.L), dtype=torch.bool),
        )
        for k in ("A_src", "A_dst", "A_type"):
            self.cpu[k] = torch.zeros((self.B, self.L), dtype=torch.long)
        self.view = {k: v.numpy() for k, v in self.cpu.items()}
        self.dev = dict(E=(r, c), **self.cpu)

    def run_slice(self, rows, vectorized):
        import worker170 as w

        start = time.perf_counter_ns()
        w.GraphTier.pack_and_copy(self, rows, vectorized)
        packed = time.perf_counter_ns()
        out = w._predict(self.net, self.dev)[: len(rows)].numpy().copy()
        return out, packed - start, time.perf_counter_ns() - packed


def make_worker173(net, lane, probe, batch_tiers=TIERS):
    import worker170 as w

    check_tiers(batch_tiers)
    require(probe["lane"] == lane and not net.training, "probe")

    class HostWorker:
        run_rows = w.Worker170.run_rows

    start = time.perf_counter_ns()
    work = HostWorker()
    work.net, work.lane, work.lane_id = net, lane, w.LANE_ID[lane]
    work.meta = w.Q.LANE_META[lane]
    g = w.Q.parse_item_to_graph(probe)
    work.tiers = [HostTier(net, lane, probe, b, g) for b in TIERS]
    t = work.tiers[0]
    work.n, work.ch, work.L = t.n, t.ch, t.L
    work.fallback = 0
    work.warmup_ms = (time.perf_counter_ns() - start) / 1e6
    work.device = DEVICE
    return work


def install():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only process required")
    import torch
    from . import worker_v13, arena_adapter

    require(not torch.cuda.is_initialized(), "CUDA initialized")
    torch.set_num_threads(1)
    for module in (worker_v13, arena_adapter):
        module.load_checkpoint_file = load_checkpoint_file
        module.make_worker173 = make_worker173
    return DEVICE


def smoke():
    install()
    import torch
    import numpy as np
    from . import future_search as s, worker_v13 as w

    inv = s.d.load_assets()
    panel = s.m.load()
    base = Path(os.environ["BIN"])
    require(digest(base) == s.BASE, "binary")
    out = dict(
        **DEV,
        device=DEVICE,
        source=digest(Path(__file__)),
        binary=s.BASE,
        torch=torch.__version__,
        runs={},
    )
    for model in s.m.MODELS:
        shared = w.load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[model])
        runs = {}
        for k, rows in panel.items():
            with closing(s.session(k, model, shared, inv, base, base)) as sess:
                worker = sess.ref_gs.worker
                probe = w.load_sample_item(k)
                checks = []
                for count in TIERS:
                    p = worker.run_rows([probe] * count)[0]
                    stop = 1 + len(probe["legal"])
                    require(
                        np.isfinite(p).all()
                        and np.max(np.abs(p[:, 1:stop].sum(1) - 1)) < 2e-6
                        and not np.any(p[:, stop:]),
                        "mask",
                    )
                    checks.append(p[0])
                err = max(float(np.max(np.abs(a - checks[0]))) for a in checks)
                require(err < 1e-4, "tier mismatch")
                sess.ref_gs.worker = s.Trace(worker)
                result = s.measure(sess, k, rows[0], 3)
                runs[k] = dict(
                    checkpoint=shared[1],
                    tier_disagreement=err,
                    chosen=result["actual"]["chosen_idx"],
                    work=result["work"],
                    sims=result["actual"]["sims_total"],
                    rtt_ns=result["rtt"],
                )
                print(model, k, runs[k]["chosen"], err, flush=True)
        out["runs"][model] = runs
    require(not torch.cuda.is_initialized(), "device drift")
    return out


if __name__ == "__main__":
    result = smoke()
    with Path(sys.argv[1]).open("x") as stream:
        print(json.dumps(result, indent=2), file=stream)
