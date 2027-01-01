#!/usr/bin/env python3
"""Origin166 C01: Preflight, Hardware/SIMD Audit, RTX 3070 Concurrent Inference+Training Contention, and Origin165 Baseline Reproduction."""

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
RUN165 = ROOT.parent / "quartz_origin165_abinitio_komi_v5eb_run_20261208"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
EXT_RT = DATA / "external_assets" / "runtime"
OUT = RUN / "preflight166"
OUT.mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


class ContentionProbeNet(nn.Module):
    """~0.75M-param QCN-RT-scale module for real RTX 3070 standalone vs concurrent contention measurement."""

    def __init__(self, N=64, d_x=16, d=128, K=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(d_x, d), nn.GELU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, K, d) * 0.05)
        self.kv = nn.Linear(d, 2 * d)
        enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=2 * d, batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(enc, num_layers=3)
        self.pol = nn.Linear(d, 1)
        self.val = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1), nn.Tanh())
        self.d = d

    def forward(self, x):
        h = self.stem(x)
        B = h.size(0)
        k, v = self.kv(h).chunk(2, dim=-1)
        att = torch.softmax(
            (self.q.expand(B, -1, -1) @ k.transpose(-1, -2)) / math.sqrt(self.d), dim=-1
        )
        u = att @ v
        sq = (u * u).sum(dim=-1, keepdim=True)
        c = (sq / (1.0 + sq)) * u / (sq.sqrt() + 1e-8)
        cp = self.tr(c)
        val = self.val(cp.mean(dim=1)).squeeze(-1)
        pol = self.pol(h).squeeze(-1)
        return pol, val


def run_gpu_contention_bench():
    assert torch.cuda.is_available(), "CUDA required on RTX 3070"
    dev = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.zeros(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t_gpu_start = torch.cuda.Event(enable_timing=True)
    t_gpu_end = torch.cuda.Event(enable_timing=True)
    model_inf = ContentionProbeNet().to(dev).eval()
    model_trn = ContentionProbeNet().to(dev).train()
    opt = torch.optim.AdamW(model_trn.parameters(), lr=1e-3)
    n_params = sum(p.numel() for p in model_inf.parameters())

    t_gpu_start.record()
    # Warmup
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model_inf(torch.randn(32, 64, 16, device=dev))
    torch.cuda.synchronize(dev)

    standalone = {}
    for bs in (1, 8, 32, 64):
        x = torch.randn(bs, 64, 16, device=dev)
        lats = []
        for _ in range(40):
            s = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model_inf(x)
            torch.cuda.synchronize(dev)
            lats.append((time.perf_counter() - s) * 1e3)
        standalone[f"bs{bs}"] = dict(
            median_ms=float(np.median(lats)),
            p95_ms=float(np.quantile(lats, 0.95)),
            p99_ms=float(np.quantile(lats, 0.99)),
            throughput_pos_per_s=float(bs / (np.median(lats) / 1e3)),
        )

    # Concurrent inference + background training on separate CUDA stream
    stop_flag = threading.Event()
    train_steps = [0]
    s_trn = torch.cuda.Stream(device=dev)

    def bg_train():
        x_tr = torch.randn(64, 64, 16, device=dev)
        y_p = torch.randn(64, 64, device=dev)
        y_v = torch.randn(64, device=dev)
        while not stop_flag.is_set():
            with torch.cuda.stream(s_trn):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p, v = model_trn(x_tr)
                    loss = F.mse_loss(p, y_p) + F.mse_loss(v, y_v)
                loss.backward()
                opt.step()
            s_trn.synchronize()
            train_steps[0] += 1

    th = threading.Thread(target=bg_train, daemon=True)
    th.start()
    time.sleep(0.05)
    concurrent = {}
    s_inf = torch.cuda.Stream(device=dev)
    for bs in (1, 8, 32, 64):
        x = torch.randn(bs, 64, 16, device=dev)
        lats = []
        for _ in range(40):
            s = time.perf_counter()
            with (
                torch.cuda.stream(s_inf),
                torch.no_grad(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                _ = model_inf(x)
            s_inf.synchronize()
            lats.append((time.perf_counter() - s) * 1e3)
        concurrent[f"bs{bs}"] = dict(
            median_ms=float(np.median(lats)),
            p95_ms=float(np.quantile(lats, 0.95)),
            p99_ms=float(np.quantile(lats, 0.99)),
            contention_ratio_p50=float(
                np.median(lats) / standalone[f"bs{bs}"]["median_ms"]
            ),
            contention_ratio_p99=float(
                np.quantile(lats, 0.99) / standalone[f"bs{bs}"]["p99_ms"]
            ),
        )
    stop_flag.set()
    th.join(timeout=5.0)
    t_gpu_end.record()
    torch.cuda.synchronize(dev)
    gpu_s = float(t_gpu_start.elapsed_time(t_gpu_end) / 1000.0)
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024))
    peak_reserved_mib = float(torch.cuda.max_memory_reserved(dev) / (1024 * 1024))
    return dict(
        schema="origin166_gpu_contention/v1",
        device=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        probe_model_params=n_params,
        standalone=standalone,
        concurrent_with_bg_training=concurrent,
        concurrent_bg_train_steps=train_steps[0],
        peak_vram_allocated_mib=peak_vram_mib,
        peak_vram_reserved_mib=peak_reserved_mib,
        gpu_seconds=gpu_s,
    )


def main():
    c0, w0 = time.process_time(), time.perf_counter()
    # 1. CPU flags & RAM & Disk
    cpuinfo = Path("/proc/cpuinfo").read_text()
    flags_line = next((l for l in cpuinfo.splitlines() if l.startswith("flags")), "")
    has_avx2 = " avx2 " in f" {flags_line} "
    has_fma = " fma " in f" {flags_line} "
    has_avx512f = " avx512f " in f" {flags_line} "
    disk_root_gb = shutil.disk_usage("/home/cosmosapjw").free / (1024**3)
    disk_ext_gb = shutil.disk_usage("/mnt/extdrive").free / (1024**3)

    # 2. Check all 8 external runtimes + OpenSpiel othello
    rt_checks = {
        "stockfish": (EXT_RT / "stockfish").exists(),
        "pons": (EXT_RT / "pons").exists(),
        "gnugo": (EXT_RT / "gnugo").exists(),
        "mohex": (EXT_RT / "mohex").exists(),
        "rapfi_search": (EXT_RT / "rapfi_search").exists(),
        "rapfi_nnue": (EXT_RT / "rapfi_nnue").exists(),
        "nn7": (EXT_RT / "nn7").exists(),
        "open_spiel": (EXT_RT / "open_spiel").exists(),
    }
    os_site = next((EXT_RT / "open_spiel/venv/lib").glob("python*/site-packages"))
    sys.path.insert(0, str(os_site))
    import pyspiel

    othello_avail = "othello" in pyspiel.registered_names()

    # 3. Check Origin165 binary & baseline reproduction
    bin165 = RUN165 / "native165" / "mcts_demo165"
    bin165_sha = sha(bin165)
    assert (
        bin165_sha == "67fcc2e11b41a2c4a92986a46d68d992c8aa7791a351b2846a368ddeade17ae9"
    )

    # Quick Origin165 baseline sanity check via mcts_demo165 --hetero139 tictactoe test
    proc = subprocess.run(
        [str(bin165), "--hetero139", "tictactoe", "test"],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "QUARTZ165_V5_EB": "1", "OMP_NUM_THREADS": "1"},
    )
    baseline_ok = proc.returncode == 0 and len(proc.stdout.splitlines()) >= 1

    # 4. Run live RTX 3070 contention benchmark
    gpu_bench = run_gpu_contention_bench()
    (OUT / "GPU_CONTENTION166.json").write_text(
        json.dumps(gpu_bench, indent=2, sort_keys=True) + "\n"
    )

    frozen_sha = sha(D / "PREDICTIONS166_FROZEN.json")
    r10_check = json.loads((D / "R10_CHECK.json").read_text())
    assert frozen_sha == r10_check["frozen_sha256"]

    preflight = dict(
        schema="origin166_preflight/v1",
        hostname=platform.node(),
        cpu_count=os.cpu_count(),
        simd_flags=dict(avx2=has_avx2, fma=has_fma, avx512f=has_avx512f),
        disk_free_gb=dict(home=disk_root_gb, extdrive=disk_ext_gb),
        external_runtimes=rt_checks,
        openspiel_othello_available=othello_avail,
        parent_binary165_sha256=bin165_sha,
        parent_baseline_repro_ok=baseline_ok,
        frozen_predictions_sha256=frozen_sha,
        gpu_contention_summary=dict(
            device=gpu_bench["device"],
            probe_params=gpu_bench["probe_model_params"],
            bs1_standalone_ms=gpu_bench["standalone"]["bs1"]["median_ms"],
            bs32_standalone_ms=gpu_bench["standalone"]["bs32"]["median_ms"],
            bs32_concurrent_p50_ratio=gpu_bench["concurrent_with_bg_training"]["bs32"][
                "contention_ratio_p50"
            ],
            bs32_concurrent_p99_ms=gpu_bench["concurrent_with_bg_training"]["bs32"][
                "p99_ms"
            ],
            peak_vram_reserved_mib=gpu_bench["peak_vram_reserved_mib"],
            gpu_seconds=gpu_bench["gpu_seconds"],
        ),
        host_cpu_seconds=time.process_time() - c0,
        wall_seconds=time.perf_counter() - w0,
        pass_=bool(
            has_avx2
            and has_fma
            and all(rt_checks.values())
            and othello_avail
            and baseline_ok
            and gpu_bench["peak_vram_reserved_mib"] < 4096.0
        ),
    )
    (OUT / "PREFLIGHT166.json").write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n"
    )
    print("PREFLIGHT166", json.dumps(preflight, indent=2, sort_keys=True), flush=True)
    assert preflight["pass_"]


if __name__ == "__main__":
    main()
