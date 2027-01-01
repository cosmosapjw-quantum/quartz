#!/usr/bin/env python3
"""Origin164 C01 machine contract & verification of parent Origin163 SHAs, 23 frozen models,
8 inherited REPAIR8_163 models, 8 external engine runtimes, and GPU/CPU environments."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import common164 as C
import engine164 as E

DR = C.RUN / "pending_stage_drafts"
CPY = "/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python"
GPY = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    # 1. Verify parent binary
    bin163_sha = E.sha(E.BINARY163)
    assert bin163_sha == E.BINARY163_SHA, (bin163_sha, E.BINARY163_SHA)

    # 2. Verify all 23 frozen models
    frozen_shas = {}
    for lane in E.lanes():
        p = E.frozen_model(lane)
        ident = E.model_identity(p)
        frozen_shas[lane] = dict(
            sha256=ident["sha256"],
            bytes=ident["bytes"],
            hidden=ident["hidden"],
            n_actions=ident["n_actions"],
        )
    assert len(frozen_shas) == 23

    # 3. Copy & SHA-verify the 8 inherited REPAIR8_163 models into RUN/models164/repaired/
    rep_dir = E.RUN / "models164" / "repaired"
    rep_dir.mkdir(parents=True, exist_ok=True)
    e163 = E.read(C.P163 / "EVIDENCE163.json")
    inherited_rep8 = {}
    for lane in E.REPAIR8_163:
        src = E.RUN163 / "models163" / "repaired" / f"{lane}.bin"
        dst = rep_dir / f"{lane}.bin"
        src_sha = E.sha(src)
        if not dst.exists() or E.sha(dst) != src_sha:
            shutil.copy2(src, dst)
        assert E.sha(dst) == src_sha
        inherited_rep8[lane] = dict(
            sha256=src_sha, bytes=dst.stat().st_size, source=str(src)
        )
    assert len(inherited_rep8) == 8

    # 4. Verify external runtime inventory from R06
    hetero = E.read(E.RUN / "probe164" / "HETERO_INVENTORY164.json")
    assert hetero["engine_count"] == 8 and set(hetero["families_covered"]) == set(
        E.FAMILIES
    )

    # 5. Check RTX 3070 CUDA availability
    gpu_info = subprocess.check_output(
        [
            GPY,
            "-c",
            "import torch, json; print(json.dumps({'cuda': torch.cuda.is_available(), 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'torch': torch.__version__}))",
        ],
        text=True,
    ).strip()
    gpu_obj = json.loads(gpu_info)
    assert gpu_obj["cuda"] is True, gpu_obj

    # 6. Verify frozen predictions from R10
    preds = E.read(C.D / "PREDICTIONS164_FROZEN.json")
    assert len(preds["predictions"]) == 14

    contract = dict(
        schema="origin164_contract/v1",
        parent_head=C.PARENT,
        parent_tree=C.PARENT_TREE,
        parent_harness_sha256=C.PARENT_HARNESS_SHA,
        parent_mutations_sha256=C.PARENT_MUTATIONS_SHA,
        binary163_path=str(E.BINARY163),
        binary163_sha256=bin163_sha,
        cpu_python=CPY,
        gpu_python=GPY,
        gpu_info=gpu_obj,
        frozen_models_23=frozen_shas,
        inherited_repair8_163=inherited_rep8,
        repair8_164_targets=list(E.REPAIR8_164),
        external_engines_8={
            k: dict(sha256=v["sha256"], families=v["families"], smoke_ok=v["smoke_ok"])
            for k, v in hetero["engines"].items()
        },
        predictions_frozen_sha256=E.sha(C.D / "PREDICTIONS164_FROZEN.json"),
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    C.write(C.D / "CONTRACT164.json", contract)
    chk = dict(
        stage="C01",
        pass_=True,
        binary163_ok=True,
        frozen_models=23,
        inherited_repair8_163=8,
        external_engines=8,
        cuda_available=gpu_obj["cuda"],
        gpu_device=gpu_obj["device"],
        predictions_count=14,
        contract_sha256=E.sha(C.D / "CONTRACT164.json"),
        checker_sha256=E.sha(__file__),
    )
    chk["pass"] = bool(chk.pop("pass_"))
    E.write(DR / "C01_CHECK.json", chk)
    print("CHECK164 C01 PASS", gpu_obj["device"], "rep8_copied=8", flush=True)


if __name__ == "__main__":
    main()
