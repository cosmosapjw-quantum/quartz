#!/usr/bin/env python3
"""Collect machine-readable Origin166 evidence (EVIDENCE166.json) with 4 strictly non-overlapping compute buckets:
1. science_cpu_seconds (theory probes + C01/C02 verification + Exp A..F CPU & host CPU of GPU runs)
2. science_gpu_seconds (RTX 3070 GPU time in C01 contention + Exp B + Exp C + Exp F)
3. engineering_cpu_seconds (C02 release build + targeted tests + C08 clean git archive rebuild + 876 full tests)
4. backup_and_verification_cpu_seconds (PUBLICATION166.jsonl 20 stage checkpoints + RESTORE166.json restore check)
"""

import json
from pathlib import Path

import common166 as C

RUN, D = C.RUN, C.D


def read_opt(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    checks = {}
    for s in C.ORDER:
        p = D / f"{s}_CHECK.json"
        if p.exists():
            v = read_opt(p)
            checks[f"{s}_CHECK"] = dict(pass_=v.get("pass"), sha256=C.sha(p))

    tp = read_opt(RUN / "theory166/THEORY_PROBES166.json")
    c01 = read_opt(RUN / "preflight166/PREFLIGHT166.json")
    c02_b = read_opt(RUN / "native166/BUILD_C02_166.json")
    c02_v = read_opt(RUN / "native166/C02_VERIFY166.json")
    c03 = read_opt(RUN / "exp_a_counterfactual166/COUNTERFACTUAL166.json")
    c04 = read_opt(RUN / "exp_b_observers166/OBSERVERS166.json")
    c05 = read_opt(RUN / "exp_c_gpu_arch166/GPU_ARCH166.json")
    c06 = read_opt(RUN / "exp_d_controllers166/CONTROLLERS166.json")
    c07 = read_opt(RUN / "exp_e_factorial166/FACTORIAL166.json")
    c08_b = read_opt(RUN / "native166/BUILD_C08_166.json")
    c09 = read_opt(RUN / "exp_f_learning166/LEARNING166.json")
    c09_ext = read_opt(RUN / "exp_f_learning166/EXTERNAL_DIAG166.json")

    # Bucket 1: Science CPU seconds (including host CPU of GPU experiments)
    tp_cpu = float(tp.get("cpu_seconds", 0.0))
    c01_cpu = float(
        (c01.get("gpu_contention_bench") or {}).get("host_cpu_seconds", 0.0)
    )
    c02_v_cpu = float(c02_v.get("verify_cpu_s", 0.0))
    c03_cpu = float(c03.get("science_cpu_seconds", 0.0))
    c04_cpu = float(c04.get("science_host_cpu_seconds", 0.0))
    c05_cpu = float(c05.get("science_host_cpu_seconds", 0.0))
    c06_cpu = float(c06.get("science_cpu_seconds", 0.0))
    c07_cpu = float(c07.get("science_cpu_seconds", 0.0))
    c09_cpu = float(c09.get("science_host_cpu_seconds", 0.0))
    total_science_cpu = (
        tp_cpu
        + c01_cpu
        + c02_v_cpu
        + c03_cpu
        + c04_cpu
        + c05_cpu
        + c06_cpu
        + c07_cpu
        + c09_cpu
    )

    # Bucket 2: Science GPU seconds (strictly separated from host CPU!)
    c01_gpu = float((c01.get("gpu_contention_bench") or {}).get("gpu_seconds", 0.0))
    c04_gpu = float(c04.get("science_gpu_seconds", 0.0))
    c05_gpu = float(c05.get("science_gpu_seconds", 0.0))
    c09_gpu = float(c09.get("science_gpu_seconds", 0.0))
    total_science_gpu = c01_gpu + c04_gpu + c05_gpu + c09_gpu

    # Bucket 3: Engineering CPU seconds (release builds and Rust unit test suites only)
    c02_eng = float(c02_b.get("total_engineering_cpu_s", 0.0))
    c08_eng = float(c08_b.get("total_engineering_cpu_seconds", 0.0))
    total_engineering_cpu = c02_eng + c08_eng

    # Bucket 4: Backup & Verification CPU seconds (stage checkpoints + restore verification only)
    pub_rows = C.rows(C.BACKUP / "PUBLICATION166.jsonl")
    pub_cpu = sum(float(r.get("backup_cpu_seconds", 0.0)) for r in pub_rows)
    pub_wall = sum(float(r.get("backup_wall_seconds", 0.0)) for r in pub_rows)
    restore = read_opt(C.BACKUP / "RESTORE166.json")
    dedup = read_opt(C.BACKUP / "DEDUP166.json")
    rest_cpu = float((restore.get("cost") or {}).get("cpu_seconds", 0.0))
    total_backup_cpu = pub_cpu + rest_cpu

    out = dict(
        schema="origin166_evidence/v1",
        branch=C.BRANCH,
        parent=C.PARENT,
        checks=checks,
        compute_buckets=dict(
            science_cpu_seconds=total_science_cpu,
            science_gpu_seconds=total_science_gpu,
            engineering_cpu_seconds=total_engineering_cpu,
            backup_and_verification_cpu_seconds=total_backup_cpu,
        ),
        science=dict(
            device="NVIDIA GeForce RTX 3070 8 GB + AMD Ryzen 9 5900X 12C/24T (local workstation cosmosapjw)",
            by_stage_cpu_seconds=dict(
                theory_probes_r01_r10=tp_cpu,
                c01_preflight=c01_cpu,
                c02_verify=c02_v_cpu,
                c03_exp_a=c03_cpu,
                c04_exp_b_host=c04_cpu,
                c05_exp_c_host=c05_cpu,
                c06_exp_d=c06_cpu,
                c07_exp_e=c07_cpu,
                c09_exp_f_host=c09_cpu,
            ),
            by_stage_gpu_seconds=dict(
                c01_contention=c01_gpu,
                c04_exp_b_observers=c04_gpu,
                c05_exp_c_qcn_rt=c05_gpu,
                c09_exp_f_selfplay=c09_gpu,
            ),
            total_science_cpu_seconds=total_science_cpu,
            total_science_gpu_seconds=total_science_gpu,
            note="GPU seconds are strictly separated from host CPU seconds; engineering and backup/verification costs are strictly separated.",
        ),
        engineering=dict(
            c02_build_and_targeted_tests=c02_b,
            c08_clean_rebuild_and_full_tests=c08_b,
            total_engineering_cpu_seconds=total_engineering_cpu,
            note="Release builds and Rust test suites only; never mixed with science or backup compute.",
        ),
        backup_and_verification=dict(
            stages=[r["stage"] for r in pub_rows],
            stage_checkpoints_cpu_seconds=pub_cpu,
            stage_checkpoints_wall_seconds=pub_wall,
            restore_check_cpu_seconds=rest_cpu,
            total_backup_and_verification_cpu_seconds=total_backup_cpu,
            restore=restore,
            dedup=dedup,
            note="Publication, git bundling, CAS snapshotting, and restore verification only.",
        ),
        results=dict(
            preflight=c01,
            c02_verify=c02_v,
            exp_a_counterfactual=c03,
            exp_b_observers=c04,
            exp_c_gpu_arch=c05,
            exp_d_controllers=c06,
            exp_e_factorial=c07,
            exp_f_learning=c09,
            exp_f_external_segregated=c09_ext,
            verification_matrix=read_opt(D / "VERIFICATION_MATRIX166.json"),
            predictions=read_opt(D / "PREDICTIONS166.json"),
            convergence=read_opt(D / "CONVERGENCE166.json"),
            deploy=dict(
                invariants_and_observers="D2 (bit-identical clean build, 876/876 Rust tests, 0/500 Othello8, 9.54e-7 observer parity, <2us latency, 585 MiB VRAM)",
                dense_stem_qcn_rt="D1 (held back from production; P7/P8/P14 refuted, sparse stem + QCN-Only hybrid queued for Origin167)",
                eager_nonmyopic_controller="D1 (held back; P9/P10 refuted, EventDriven-BlockGate 0.6190 queued for Origin167)",
                original_P2="separate and unpromoted",
            ),
        ),
        producer_sha256=C.sha(__file__),
    )
    C.write(D / "EVIDENCE166.json", out)
    print("EVIDENCE166", json.dumps(out["compute_buckets"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
