#!/usr/bin/env python3
"""Serialize the authorized C06 recovery and C07-C10 closure; never auto-retry.

Each child retains its original validation contract. Failures stop this runner;
admitted stages, failed bytes and partial receipts are preserved for diagnosis.
Exact-final-HEAD CI observation and final closure recording remain separate.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
RUN = ROOT.parent / "quartz_origin156_amortized_memory_run_20261205"
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
sys.path.insert(0, str(D))
import hot_backup156 as H

PINS = {
    "run_bulk_preseed_v3_156.py": "feaec549824a49ae0095f367a3f0bf29233bbde885cc7027cecfae8c94e733e2",
    "resume_C06_mirror_v3_156.py": "0a0f5173c5acdd1857ffb3a59b492c47ecde0b06e7cc962a136496f2e4367fd3",
    "publish_remaining156.py": "1386b67f22fa9f4431a6d28fbbe630f01a58011587e7816a62c2419142b06226",
    "finalize_research156.py": "fc4acb296718cebcfc03c284937589ca75b1092aa4c9831e17d03b17734eb920",
    "restore156.py": "afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0",
    "cleanup_hot_backup156.py": "5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26",
    "archive_cleanup/cleanup_readiness_archive156.py": "6ec341bca1817deb65cfc06254c872f1428a65020e35b8f7d25654e74d13bdc1",
    "cleanup_interrupted_partial_v3_156.py": "21ec45182673aab55bbf41ee177e9beeb72842527684df7810444039828fb1e4",
}
PROGRESS = OPS / "FINISH_OPERATIONS_V3_156.json"
progress = dict(
    schema="origin156_authorized_portable_serial_operations/v3",
    phases=[],
    completed=False,
)


def record(phase, **fields):
    progress.update(phase=phase, observed_unix_ns=time.time_ns(), **fields)
    H.write_json(PROGRESS, progress)
    print(json.dumps(dict(phase=phase, **fields), ensure_ascii=False), flush=True)


def execute(label, relative, arguments):
    assert H.stable_sha(D / relative)[0] == PINS[relative]
    log = OPS / (label + ".log")
    dispatch = OPS / (label + "_DISPATCH.json")
    assert not log.exists() and not dispatch.exists(), "preserve prior action attempt"
    command = [sys.executable, "-B", "-u", str(D / relative), *arguments]
    record("running_" + label)
    start = time.monotonic()
    with log.open("x") as stream:
        result = subprocess.run(
            command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
        )
    value = dict(
        command=command,
        returncode=result.returncode,
        elapsed_s=time.monotonic() - start,
        source_sha256=PINS[relative],
        log_sha256=H.stable_sha(log)[0],
    )
    H.write_json(dispatch, value)
    progress["phases"].append(dict(label=label, **value))
    record("returned_" + label, last_returncode=result.returncode)
    assert result.returncode == 0, "child failed; no automatic retry or next action"


def preserve(source, relative):
    target = RUN / "verification156/storage_recovery_v3" / relative
    assert not target.exists(), "preserve any previous recovery attempt"
    digest, info = H.stable_sha(source)
    H.copy_verified(source, target, digest, info["bytes"])
    return dict(
        source=str(source), destination=str(target), sha256=digest, bytes=info["bytes"]
    )


def main():
    assert __debug__ and len(sys.argv) == 2 and not PROGRESS.exists()
    progress["qmc_guard_session"] = sys.argv[1]
    assert len(sys.argv[1]) >= 16 and all(c.isalnum() or c in "-_" for c in sys.argv[1])
    record(
        "checking_V3_source_and_authority_preflight",
        runner_sha256=H.stable_sha(Path(__file__))[0],
    )
    for relative, digest in PINS.items():
        assert H.stable_sha(D / relative)[0] == digest, relative
    assert (
        H.stable_sha(D / "hot_backup156.py")[0]
        == "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac"
    )
    assert H.load_state()["last_external_stage"] == "C05"
    assert H.git("rev-parse", "HEAD") == "3efec7673ddd1237363584f4b7b2a3d3f72d61bd"
    assert len((D / "STAGES156.jsonl").read_text().splitlines()) == 16
    assert (
        H.stable_sha(D / "MATHHARNESS156.json")[0]
        == "bd72613820bf1f059428941c7227fbc8c0f0a612555776c9090f3cef1e56ea34"
    )
    old_finish = H.read_json_verified(OPS / "FINISH_OPERATIONS156.json")
    assert (
        old_finish["phase"] == "failed_preserve_all_evidence"
        and old_finish["completed"] is False
    )
    record(
        "starting_verified_V2_plan_recovery",
        runner_sha256=H.stable_sha(Path(__file__))[0],
    )
    execute("BULK_V3_DRIVER156", "run_bulk_preseed_v3_156.py", [])
    path = OPS / "BULK_C06_PRESEED_V3_DISPATCH156.json"
    dispatch = H.read_json_verified(path)
    assert dispatch["exit_code"] == 0
    preseed_path = Path(dispatch["result"]["receipt"])
    assert (
        preseed_path.is_relative_to(OPS / "bulk_preseed156_v3")
        and preseed_path.name == "RESULT.json"
    )
    preseed = H.read_json_verified(preseed_path, dispatch["receipt_sha256"])
    assert (
        preseed["source_sha256"]
        == "909b056e585d9c525a72df34a9799f1bef773093247a513dfaf74fc111adab0a"
    )
    assert (
        preseed["status"]
        == "unpublished_portable_staging_barrier_and_incremental_readback_verified"
    )
    record("preserving_completed_storage_evidence")
    evidence = []
    names = [
        "C06_MIRROR_INTERRUPT156.json",
        "C06_POST_INTERRUPT_PARTIALS156.json",
        "C06_BULK_V1_STOP156.json",
        "BULK_C06_PRESEED156.log",
        "BULK_C06_PRESEED_DISPATCH156.json",
        "BULK_C06_PRESEED_V2_156.log",
        "BULK_C06_PRESEED_V2_DISPATCH156.json",
        "C06_V2_NO_MOVE_FAILURE156.json",
        "FINISH_OPERATIONS156.json",
        "FS_PORTABILITY_PROBE156.json",
        "fs_portability_probe156.py",
        "BULK_C06_PRESEED_V3_156.log",
        "BULK_C06_PRESEED_V3_DISPATCH156.json",
    ]
    for name in names:
        evidence.append(preserve(OPS / name, name))
    for name in ("PLAN.json", "JOURNAL.jsonl", "RESULT.json"):
        evidence.append(
            preserve(
                OPS / "bulk_preseed156_v2/C06-1796453940755797619" / name,
                "bulk_v2_failed/" + name,
            )
        )
        evidence.append(preserve(preseed_path.parent / name, "bulk_v3/" + name))
    path = D / "STORAGE_RECOVERY_V3_156.json"
    assert not path.exists()
    H.write_json(
        path,
        dict(
            schema="origin156_actual_portable_storage_recovery/v3",
            state_at_creation="C06_Git_HOT_complete_C05_external_before_original_mirror_resume",
            evidence=evidence,
            helper_sha256=preseed["source_sha256"],
            portable_source_sha256=preseed["portable_source_sha256"],
            helper_elapsed_s=preseed["elapsed_wall_s"],
            helper_bytes_copied=preseed["bytes_copied"],
            source_CAS_stream_hashed=preseed["source_CAS_fully_hashed"],
            source_CAS_manifest_coverage=preseed["source_CAS_covered_by_manifest"],
            destination_CAS_full_readback=len(
                preseed["destination_CAS_fully_hashed_after_barrier"]
            ),
            destination_CAS_unchanged_C05_reuse=len(
                preseed["destination_CAS_reused_published_C05"]
            ),
            deferred_HOT_full_validation="unchanged original mirror, required next",
            new_scientific_trials=0,
            no_claim_of_isolated_storage_speedup=True,
        ),
    )
    execute(
        "C06_MIRROR_V3_RESUME156", "resume_C06_mirror_v3_156.py", [str(preseed_path)]
    )
    for name in (
        "C06_CHECKPOINT_attempt02.log",
        "C06_CHECKPOINT_DISPATCH_attempt02.json",
    ):
        preserve(OPS / name, name)
    execute("REMAINING_V3_PUBLICATION156", "publish_remaining156.py", [])
    assert H.load_state()["last_external_stage"] == "C10"
    head = H.git("rev-parse", "HEAD")
    record("C10_published_starting_external_restore", final_head=head)
    execute(
        "C10_RESTORE156",
        "restore156.py",
        ["C10", "--backup-dir", str(EXTERNAL), "--scratch-dir", str(ROOT.parent)],
    )
    assert (
        H.read_json_verified(EXTERNAL / "READBACK-C10.json")["status"]
        == "implementation_verified"
    )
    execute(
        "C10_HOT_CLEANUP156", "cleanup_hot_backup156.py", ["--execute", "--quiescent"]
    )
    execute(
        "C10_READINESS_CLEANUP156",
        "archive_cleanup/cleanup_readiness_archive156.py",
        ["--execute", "--quiescent"],
    )
    execute(
        "C10_PARTIAL_CLEANUP156",
        "cleanup_interrupted_partial_v3_156.py",
        ["--execute", "--quiescent"],
    )
    record(
        "ready_for_exact_HEAD_CI_and_final_receipt",
        completed=True,
        final_head=head,
        final_CI_observed_here=False,
        final_operational_receipt_created_here=False,
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if PROGRESS.exists():
            record(
                "failed_preserve_all_evidence",
                completed=False,
                error=repr(error),
                automatic_retry=False,
            )
        raise
