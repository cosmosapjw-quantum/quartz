#!/usr/bin/env python3
"""Origin161 R07 serving envelope: GPU and CPU inference cost of the QZ139MLP family per call.

One call = host features (batch x 256 float32) -> device -> forward (relu MLP, masked softmax over A
actions, tanh value) -> policy and value back on the host. GPU: CUDA, synchronised wall time per call
(median of repeated calls after warm-up). CPU reference: the same forward in torch with one thread.
The native search evaluates one leaf per simulation (sequential PUCT), so the batch-1 row is the
deployment-relevant one; larger batches show what a batched search would need.
"""

import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

RUN = (
    Path(__file__).resolve().parents[4] / "quartz_origin161_distill_deploy_run_20261207"
)

WIDTHS = (2, 8, 32, 128)
ACTIONS = (82, 362, 4672)
BATCHES = (1, 8, 64, 512, 4096)
REPEATS = 200


def model(h, a, device):
    g = torch.Generator().manual_seed(161007 + h + a)
    return dict(
        w1=torch.randn(h, 256, generator=g).to(device) * 0.06,
        b1=torch.zeros(h, device=device),
        wp=torch.randn(a, h, generator=g).to(device) * 0.1,
        bp=torch.zeros(a, device=device),
        wv=torch.randn(h, generator=g).to(device) * 0.1,
        bv=torch.zeros((), device=device),
    )


@torch.no_grad()
def call(p, x_host, mask_host, device):
    x = x_host.to(device, non_blocking=False)
    mask = mask_host.to(device, non_blocking=False)
    z = torch.relu(x @ p["w1"].T + p["b1"])
    logits = (z @ p["wp"].T + p["bp"]).masked_fill(~mask, -1e9)
    policy = torch.softmax(logits, -1)
    value = torch.tanh(z @ p["wv"] + p["bv"])
    return policy.cpu(), value.cpu()


def time_calls(p, b, a, device):
    x = (
        torch.randn(b, 256).pin_memory()
        if device.type == "cuda"
        else torch.randn(b, 256)
    )
    mask = torch.rand(b, a) < 0.5
    mask[:, 0] = True
    if device.type == "cuda":
        mask = mask.pin_memory()
    for _ in range(20):
        call(p, x, mask, device)
    samples = []
    for _ in range(REPEATS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        call(p, x, mask, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples.append(time.perf_counter_ns() - t0)
    return statistics.median(samples)


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    rows = []
    wall0 = time.perf_counter()
    for a in ACTIONS:
        for h in WIDTHS:
            pg, pc = model(h, a, gpu), model(h, a, cpu)
            for b in BATCHES:
                g_ns = time_calls(pg, b, a, gpu)
                c_ns = time_calls(pc, b, a, cpu) if b <= 512 else None
                rows.append(
                    dict(
                        actions=a,
                        width=h,
                        batch=b,
                        gpu_call_us=g_ns / 1e3,
                        gpu_per_position_us=g_ns / 1e3 / b,
                        cpu_torch_call_us=None if c_ns is None else c_ns / 1e3,
                        cpu_torch_per_position_us=None
                        if c_ns is None
                        else c_ns / 1e3 / b,
                    )
                )
                print(
                    "SERVE161",
                    a,
                    h,
                    b,
                    round(g_ns / 1e3, 1),
                    None if c_ns is None else round(c_ns / 1e3, 1),
                    flush=True,
                )
    value = dict(
        schema="origin161_serving_envelope/v1",
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        repeats=REPEATS,
        rows=rows,
        wall_s=time.perf_counter() - wall0,
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        unit="microseconds per call (median), host-to-host including transfers; GPU timing synchronised",
    )
    out = RUN / "theory161" / "SERVE161.json"
    out.write_text(json.dumps(value, sort_keys=True, indent=1) + "\n")


if __name__ == "__main__":
    main()
