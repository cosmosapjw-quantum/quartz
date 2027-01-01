#!/usr/bin/env python3
"""Restore current research source and selected executable consumers from backups."""

from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import shutil
import subprocess
import time
import common158 as c

RESTORE = c.RUN.parent / "quartz158_independent_restore_20261206"
PARENT_RESTORE = c.RUN.parent / "quartz157_independent_restore_20261206"


def run(argv, cwd=None, timeout=None):
    result = subprocess.run(
        argv, cwd=cwd, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        raise RuntimeError(
            dict(
                argv=argv,
                exit=result.returncode,
                stdout=result.stdout[-4000:],
                stderr=result.stderr[-4000:],
            )
        )
    return result.stdout.strip()


def selected(name):
    if name in ("learning158/PANEL158.json", "head158/bin/head158"):
        return True
    for lane in ("gomoku7", "go5_cn"):
        sd = "1585101"
        if name in (
            f"learning158/models/{lane}/{sd}/J.bin",
            f"learning158/models/{lane}/{sd}/J.fit.json",
            f"head158/inputs/{lane}/{sd}/input.bin",
        ):
            return True
        if name.startswith(f"learning158/gradients/{lane}/{sd}/J/"):
            return True
        if name.startswith(f"head158/runs/fixed/0/{lane}/{sd}/cv_adaptive1."):
            return True
        for mode in ("fixed", "cpu"):
            if name.startswith(
                f"head_deploy158/models/{mode}/{lane}/{sd}/cv_adaptive1."
            ):
                return True
    return False


def restore(stage):
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    c.anchor_check()
    dependency = c.read(c.BACKUP / "BASE158.json")
    for name, digest in dependency["parent_receipts"].items():
        if c.sha(c.PARENT_BACKUP / name) != digest:
            raise ValueError("retained parent dependency receipt changed: " + name)
    parent_receipt = c.read(c.PARENT_BACKUP / "RESTORE_C10157.json")
    if parent_receipt["head"] != c.PARENT or parent_receipt["status"] != "completed":
        raise ValueError("parent restore evidence not applicable")
    parent_repo = PARENT_RESTORE / "repo"
    if run(["git", "rev-parse", "HEAD"], parent_repo) != c.PARENT:
        raise ValueError("retained independently restored parent source changed")
    if run(["git", "rev-parse", "HEAD^{tree}"], parent_repo) != c.PARENT_TREE:
        raise ValueError("retained independently restored parent tree changed")
    if run(["git", "status", "--porcelain", "--untracked-files=no"], parent_repo):
        raise ValueError("retained restored parent tracked source dirty")
    manifest_path = c.BACKUP / f"MANIFEST-{stage}.json"
    manifest = c.read(manifest_path)
    publication = next(
        x for x in c.rows(c.BACKUP / "PUBLICATION158.jsonl") if x["stage"] == stage
    )
    if c.sha(manifest_path) != publication["manifest_sha256"]:
        raise ValueError("stage manifest differs from published receipt")
    bundle = c.BACKUP / manifest["bundle"]
    if c.sha(bundle) != manifest["bundle_sha256"]:
        raise ValueError("stage bundle changed")
    RESTORE.mkdir(exist_ok=True)
    repo = RESTORE / "repo"
    if not repo.exists():
        run(["git", "clone", "--quiet", "--no-hardlinks", str(parent_repo), str(repo)])
    run(["git", "bundle", "verify", str(bundle)], repo)
    run(["git", "fetch", "--quiet", str(bundle), "HEAD"], repo)
    run(["git", "checkout", "--quiet", "--detach", manifest["head"]], repo)
    if run(["git", "rev-parse", "HEAD^{tree}"], repo) != manifest["tree"]:
        raise ValueError("backup-only source tree differs")
    restored_d = repo / "docs/research/quartz_origin158_variance_reuse_20261206"
    if c.sha(__file__) != c.sha(restored_d / "restore158.py"):
        raise ValueError("restore helper differs from published source")
    required, manifest_receipts = {}, []
    for record in c.rows(c.BACKUP / "PUBLICATION158.jsonl") + c.rows(
        c.BACKUP / "PHASE_PUBLICATION158.jsonl"
    ):
        path = c.BACKUP / record["manifest"]
        if c.sha(path) != record["manifest_sha256"]:
            raise ValueError("retained historical manifest changed")
        manifest_receipts.append(dict(path=str(path), sha256=c.sha(path)))
        for item in c.read(path)["raw_files"].values():
            key = (item["store"], item["sha256"])
            if key in required and required[key] != item["bytes"]:
                raise ValueError("inconsistent content-addressed object size")
            required[key] = item["bytes"]
    stores = {
        "origin158": c.BACKUP / "objects",
        "parent157": c.PARENT_BACKUP / "objects",
    }
    for (store, digest), size in required.items():
        path = stores[store] / digest
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError("a retained manifest object is absent or truncated")
    objects = sorted(
        p for p in stores["origin158"].iterdir() if p.is_file() and len(p.name) == 64
    )

    def verify(path):
        if c.sha(path) != path.name:
            raise ValueError("new158 CAS readback failed: " + path.name)
        return path.stat().st_size

    readback_bytes = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, size in enumerate(pool.map(verify, objects), 1):
            readback_bytes += size
            if index % 1024 == 0 or index == len(objects):
                print(
                    "RESTORE158_NEW_CAS",
                    index,
                    len(objects),
                    readback_bytes,
                    flush=True,
                )
    raw = RESTORE / "raw158"
    raw.mkdir(exist_ok=True)
    restored = []
    for name, item in manifest["raw_files"].items():
        if not selected(name):
            continue
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe backup member path")
        source = stores[item["store"]] / item["sha256"]
        if c.sha(source) != item["sha256"]:
            raise ValueError("consumed backup object readback failed")
        destination = raw.joinpath(*relative.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(item["mode"])
        if c.sha(destination) != item["sha256"]:
            raise ValueError("restored consumer differs after copy")
        restored.append(dict(name=name, **item))
    probe = restored_d / "restore_probe158.py"
    if c.sha(c.D / "restore_probe158.py") != c.sha(probe):
        raise ValueError("restored probe source identity differs")
    attempt = stage + "-" + str(time.time_ns())
    probeout = RESTORE / "probeout" / attempt
    try:
        output = run(
            [
                str(c.ROOT / "venv/bin/python"),
                str(probe),
                str(repo),
                str(raw),
                str(PARENT_RESTORE / "base"),
                str(PARENT_RESTORE / "raw157"),
                "--output",
                str(probeout),
            ],
            cwd=repo,
            timeout=120,
        )
    finally:
        # Preserve actual replay logs/failure prefixes in the next raw snapshot;
        # copied inherited context remains exactly reconstructible from its backups.
        for path in sorted(probeout.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(probeout)
            if "inherited_context" in rel.parts or "__pycache__" in rel.parts:
                continue
            kept = c.RUN / "restore158" / attempt / rel
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, kept)
            if c.sha(path) != c.sha(kept):
                raise ValueError("probe output copy changed")
    probe_result = json.loads(output.splitlines()[-1])
    value = dict(
        schema="origin158_backup_only_restore/v1",
        status="completed",
        stage=stage,
        head=manifest["head"],
        tree=manifest["tree"],
        manifest_sha256=c.sha(manifest_path),
        bundle_sha256=c.sha(bundle),
        source_script_sha256=c.sha(__file__),
        probe_script_sha256=c.sha(probe),
        probe=probe_result,
        restored_members=restored,
        historical_manifests=manifest_receipts,
        all_retained_manifest_objects_present=True,
        required_objects=len(required),
        origin158_all_objects_readback=len(objects),
        origin158_all_bytes_readback=readback_bytes,
        parent_evidence=dict(
            receipt_sha256=c.sha(c.PARENT_BACKUP / "RESTORE_C10157.json"),
            parent_head=c.PARENT,
            prior_full_CAS_readback_reused=True,
            current_consumed_parent_objects_reverified=True,
        ),
        parent_raw_scope="unchanged13GB parent full readback is retained evidence, not rerun; consumed binaries/assets independently checked by probe",
        runtime_dependency="installed CPython/NumPy/Torch/system libraries shared; scientific source, binary, model, inputs and gradients restored from backup only",
        orchestrator_cpu_ns=time.process_time_ns() - cpu0,
        wall_ns=time.perf_counter_ns() - wall0,
    )
    c.write(RESTORE / f"RESTORE-{stage}.json", value)
    c.write(c.RUN / f"RESTORE_{stage}158.json", value)
    c.write(c.BACKUP / f"RESTORE_{stage}158.json", value)
    c.sync_directory(c.BACKUP)
    print(
        "RESTORE158_COMPLETE",
        json.dumps(
            {
                k: value[k]
                for k in (
                    "stage",
                    "head",
                    "tree",
                    "origin158_all_objects_readback",
                    "origin158_all_bytes_readback",
                    "required_objects",
                )
            }
        ),
        flush=True,
    )
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["C09", "C10"])
    args = parser.parse_args()
    restore(args.stage)
