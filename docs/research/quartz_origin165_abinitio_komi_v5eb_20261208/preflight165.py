#!/usr/bin/env python3
"""Origin165 C01: Contract, hardware, parent provenance, and read-only co-tenant preflight."""

import json
import os
import subprocess
import time

import common165 as C
import engine165 as E

GPY = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"


def main():
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    parent_head = C.git("rev-parse", C.PARENT)
    assert parent_head == C.PARENT
    assert E.sha(E.BINARY164) == E.BINARY164_SHA

    frozen_shas = {l: E.sha(E.frozen_model(l)) for l in E.lanes()}
    rep14_shas = {l: E.sha(E.repaired164_model(l)) for l in E.REPAIR14_INHERITED164}
    pred_frozen = C.D / "PREDICTIONS165_FROZEN.json"
    pred_sha = E.sha(pred_frozen)
    pred_count = len(E.read(pred_frozen)["predictions"])
    assert pred_count == 15

    # Check CUDA GPU via GPY
    gpu_raw = subprocess.check_output(
        [
            GPY,
            "-c",
            "import json, torch; "
            "p=torch.cuda.get_device_properties(0); "
            "free,tot=torch.cuda.mem_get_info(0); "
            "print(json.dumps({'cuda': torch.cuda.is_available(), 'torch': torch.__version__, "
            "'name': p.name, 'free_mib': round(free/1048576,1), 'total_mib': round(tot/1048576,1)}))",
        ],
        text=True,
    )
    gpu_info = json.loads(gpu_raw)
    assert gpu_info["cuda"] and gpu_info["free_mib"] >= 6000.0, gpu_info

    # Check RAM & co-tenants (read-only)
    mem = {}
    for line in open("/proc/meminfo"):
        parts = line.split()
        if parts[0] in ("MemTotal:", "MemAvailable:"):
            mem[parts[0][:-1]] = round(int(parts[1]) / 1024.0, 1)
    assert mem["MemAvailable"] >= 16000.0, mem

    ps_out = subprocess.check_output(
        ["ps", "-eo", "user,pid,pcpu,pmem,comm", "--sort=-pcpu"], text=True
    ).splitlines()[:12]

    hetero = E.read(E.RUN / "theory165/HETERO_PLAN165.json")
    contract = dict(
        schema="origin165_contract_preflight/v1",
        parent_head=C.PARENT,
        branch=C.BRANCH,
        r10_head=C.git("rev-parse", "HEAD"),
        predictions_frozen_sha256=pred_sha,
        predictions_count=pred_count,
        binary164_sha256=E.BINARY164_SHA,
        lanes_count=len(frozen_shas),
        frozen_models_sha256=frozen_shas,
        inherited_repair14_sha256=rep14_shas,
        abinitio_lanes=list(E.ABINITIO8_165),
        repair_cn2_lanes=list(E.REPAIR_CN2_165),
        external_runtimes_count=hetero["runtime_count"],
        gpu=gpu_info,
        host_cpus=os.cpu_count(),
        host_loadavg=list(os.getloadavg()),
        host_mem_mib=mem,
        cotenant_top_processes=ps_out,
        preflight_cpu_s=time.process_time() - cpu0,
        preflight_wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "CONTRACT165.json", contract)
    print(
        "C01_PREFLIGHT_OK",
        gpu_info["name"],
        f"free_vram={gpu_info['free_mib']}MiB",
        f"avail_ram={mem['MemAvailable']}MiB",
        f"load={contract['host_loadavg'][0]:.2f}",
    )


if __name__ == "__main__":
    main()
