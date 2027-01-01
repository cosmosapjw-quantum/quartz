"""Serial C09/C10 publication and copied-helper restore; never reruns science."""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205")
D = ROOT / "docs/research/quartz_origin155_causal_memory_20261205"
HOT = ROOT.parent / "quartz_origin155_backup_hot_20261205"
OPS = HOT.with_name(HOT.name + "_operations")
EXTERNAL = Path("/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups")
PY = ROOT / "venv/bin/python"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    assert not path.exists(), "preserve existing closure attempt"
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def phase(stage, name, command):
    log = OPS / (stage + "_" + name + "_EXECUTION155.log")
    started = time.monotonic()
    with log.open("x") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    receipt = dict(
        stage=stage,
        phase=name,
        exit_code=result.returncode,
        elapsed_s=time.monotonic() - started,
        log_sha256=sha(log),
        log_path=str(log),
    )
    write(OPS / (stage + "_" + name + "_EXECUTION155.json"), receipt)
    print(json.dumps(receipt), flush=True)
    if result.returncode:
        raise RuntimeError(
            "phase failed; preserve attempt and inspect before any retry: " + name
        )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("C09", "C10"))
    args = parser.parse_args()
    stage = args.stage
    assert (
        sha(D / "hot_backup155.py")
        == "75654ca1ef1e9dcbea092cce48c8e4c0bc1876f4051aae2a633791b3707b2471"
    )
    assert (
        sha(D / "restore155.py")
        == "7be24c8f1bb74db9bdeceb7eb2d07afe04d2d4f988dbcb5896370c9458ed7469"
    )
    assert shutil.disk_usage("/tmp").free > 30_000_000_000
    harness = read(D / "MATHHARNESS155.json")
    assert harness["stage_history"][-1]["stage"] == stage
    assert len(harness["candidates"]) == (19 if stage == "C09" else 20)
    assert len(harness["components"]) == 5290
    assert sum(v["kind"] == "empirical" for v in harness["evidence"].values()) == 17
    if stage == "C09":
        assert read(D / "HOT_PREPARE_EXECUTION155.json")["exit_code"] == 0
        receipts = list(OPS.glob("PREPARE-*.json"))
        assert len(receipts) == 1
        prep = read(receipts[0])
        assert prep["status"] == "verified_independent_HOT_C08"
        write(
            D / "HOT_STORAGE155.json",
            dict(
                status=prep["status"],
                operation_receipt=str(
                    EXTERNAL / "hot_operations155" / receipts[0].name
                ),
                operation_receipt_sha256=sha(receipts[0]),
                source_sha256=prep["source_sha256"],
                historical_unique_objects=len(prep["seeded_CAS"]),
                source_counts=prep["counts"],
                rejected_current_RUN_candidates=len(prep["rejected_RUN_candidates"]),
                all_historical_CAS_fully_hashed_in_HOT=prep[
                    "all_historical_CAS_fully_hashed_in_HOT"
                ],
                external_current_CAS_scope=prep["external_current_CAS_scope"],
                logical_external_alias_changed=False,
                final_external_C10_full_restore_required=True,
            ),
        )
    else:
        text = (D / "REPORT155.md").read_text()
        assert (
            "@@C09_RESTORE_SUMMARY@@" not in text
            and "@@C10_HARNESS_TABLE@@" not in text
        )
        assert read(D / "READBACK-C09.json")["status"] == "implementation_verified"
    note = (
        "independent raw review and witnessed finite contrasts"
        if stage == "C09"
        else "close20-stage causal memory cycle and conditional payback"
    )
    checkpoint = phase(
        stage,
        "CHECKPOINT",
        [
            str(PY),
            "-B",
            "-u",
            str(D / "hot_backup155.py"),
            "checkpoint",
            stage,
            note,
            "--execute",
        ],
    )
    latest = json.loads(
        (EXTERNAL / "PUBLICATION155.jsonl").read_text().splitlines()[-1]
    )
    assert latest["stage"] == stage
    print("PUBLISHED155 " + json.dumps(latest), flush=True)
    source = HOT if stage == "C09" else EXTERNAL
    helper = source / "restore_tools" / latest["head"][:12] / "restore155.py"
    restored = phase(
        stage,
        "RESTORE",
        [
            str(PY),
            "-B",
            "-u",
            str(helper),
            stage,
            "--backup-dir",
            str(source),
            "--scratch-dir",
            "/tmp",
        ],
    )
    readback = source / ("READBACK-" + stage + ".json")
    result = read(readback)
    assert (
        result["status"] == "implementation_verified"
        and result["head"] == latest["head"]
    )
    compact = dict(
        stage=stage,
        head=result["head"],
        tree=result["tree"],
        readback_sha256=sha(readback),
        readback_source=str(readback),
        data_paths_restored=result["data_paths_restored"],
        cas_objects_checked=result["cas_objects_checked"],
        restore_elapsed_s=result["elapsed_s"],
        checkpoint_execution=checkpoint,
        restore_execution=restored,
    )
    write(OPS / ("CLOSURE-" + stage + ".json"), compact)
    if stage == "C09":
        assert not (D / "READBACK-C09.json").exists()
        shutil.copyfile(readback, D / "READBACK-C09.json")
        assert sha(D / "READBACK-C09.json") == sha(readback)
        write(D / "C09_CLOSURE155.json", compact)
    print("RESTORED155 " + json.dumps(compact), flush=True)


if __name__ == "__main__":
    main()
