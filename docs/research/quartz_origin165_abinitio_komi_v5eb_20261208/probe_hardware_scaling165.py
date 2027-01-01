#!/usr/bin/env python3
"""Origin165 R04 probe: measure live Ryzen 9 5900X L1/L3 cache-velocity for w8/w16/w32
and RTX 3070 GPU stacked M=8 SAM einsum roofline."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

import engine165 as E

GPY = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"


def main():
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY164,
        E.BINARY164_SHA,
        kernel="transposed",
        extra_env={"QUARTZ164_V5": "1", "QUARTZ162_TIE": "eb"},
    )
    nat = E.Native(E.RUN / "theory165" / "probe_hw_r04.jsonl")
    # Compare w8, w16, w32 eval speed on go9_cn and gomoku7 using existing read-only Origin164 compact checkpoints
    cpu_speed = {}
    try:
        for lane in ("gomoku7", "go9_cn", "gomoku15_omok"):
            m_paths = {
                "w8": E.RUN164
                / "models164/impact_students/repaired_evb_w8"
                / f"{lane}.bin",
                "w16": E.RUN164
                / "models164/impact_students/repaired_evb_w16"
                / f"{lane}.bin",
                "w32": E.repaired164_model(lane),
            }
            openings = E.read(E.OUT159 / "data" / lane / "play.json")[:8]
            lane_rec = {}
            for tag, mp in m_paths.items():
                if not mp.exists():
                    continue
                # Warmup
                nat.open(lane, openings[0]["history"], features=False)
                nat.fixed(str(mp), 32, E.seed("r04-warm", lane, tag))
                nat.forget()
                ns_list = []
                for idx, op in enumerate(openings):
                    nat.open(lane, op["history"], features=False)
                    r = nat.fixed(str(mp), 128, E.seed("r04-bench", lane, tag, idx))
                    ns_list.append(int(r["cpu_used_at_stop_ns"]))
                    nat.forget()
                med_ms = float(np.median(ns_list)) / 1e6
                lane_rec[tag] = dict(
                    median_cpu_ms_N128=med_ms, sims_per_cpu_s=128.0 / (med_ms / 1e3)
                )
            if "w32" in lane_rec and "w8" in lane_rec and "w16" in lane_rec:
                lane_rec["speedup_w8_vs_w32"] = (
                    lane_rec["w32"]["median_cpu_ms_N128"]
                    / lane_rec["w8"]["median_cpu_ms_N128"]
                )
                lane_rec["speedup_w16_vs_w32"] = (
                    lane_rec["w32"]["median_cpu_ms_N128"]
                    / lane_rec["w16"]["median_cpu_ms_N128"]
                )
            cpu_speed[lane] = lane_rec
    finally:
        nat.close()

    # Probe RTX 3070 GPU stacked M=8 SAM roofline via GPY
    gpu_script = r"""
import json, time, torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device('cuda:0')
res = {'device': torch.cuda.get_device_name(0), 'vram_total_mib': round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)}
for M, H, A, B in ((8, 32, 170, 256), (8, 16, 225, 256), (8, 8, 225, 256)):
    x = torch.randn(M, B, 256, device=dev)
    w1 = torch.randn(M, H, 256, device=dev, requires_grad=True)
    b1 = torch.zeros(M, H, device=dev, requires_grad=True)
    wp = torch.randn(M, A, H, device=dev, requires_grad=True)
    bp = torch.zeros(M, A, device=dev, requires_grad=True)
    wv = torch.randn(M, H, device=dev, requires_grad=True)
    bv = torch.zeros(M, device=dev, requires_grad=True)
    # warmup
    for _ in range(5):
        z = torch.relu(torch.einsum('mbd,mhd->mbh', x, w1) + b1[:, None, :])
        l = torch.einsum('mbh,mah->mba', z, wp) + bp[:, None, :]
        v = torch.tanh(torch.einsum('mbh,mh->mb', z, wv) + bv[:, None])
        (l.pow(2).mean() + v.pow(2).mean()).backward()
        for t in (w1, b1, wp, bp, wv, bv): t.grad = None
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    iters = 100
    for _ in range(iters):
        # Simulate 2-step SAM forward+backward
        for _step in range(2):
            z = torch.relu(torch.einsum('mbd,mhd->mbh', x, w1) + b1[:, None, :])
            l = torch.einsum('mbh,mah->mba', z, wp) + bp[:, None, :]
            v = torch.tanh(torch.einsum('mbh,mh->mb', z, wv) + bv[:, None])
            (l.pow(2).mean() + v.pow(2).mean()).backward()
            for t in (w1, b1, wp, bp, wv, bv): t.grad = None
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / iters
    res[f'M{M}_H{H}_A{A}'] = {'ms_per_sam_step': round(ms, 3), 'sam_steps_per_sec': round(1000.0 / ms, 1), 'peak_vram_mib': round(torch.cuda.max_memory_allocated() / (1024**2), 1)}
print(json.dumps(res))
"""
    gpu_info = json.loads(subprocess.check_output([GPY, "-c", gpu_script], text=True))

    out = dict(
        schema="origin165_r04_hardware_scaling/v1",
        host_logical_cpus=os.cpu_count(),
        host_loadavg=list(os.getloadavg()),
        cpu_cache_velocity=cpu_speed,
        gpu_roofline=gpu_info,
        recommended_concurrency=dict(
            cpu_workers_regen_selfplay=16,
            cpu_workers_eval=12,
            cpu_workers_games_short=1,
            cpu_workers_games_long=2,
            gpu_stacked_seeds=8,
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory165" / "HW_SCALING165.json", out)
    print("R04_HW_DONE", json.dumps(dict(cpu_speed=cpu_speed, gpu=gpu_info), indent=2))


if __name__ == "__main__":
    main()
