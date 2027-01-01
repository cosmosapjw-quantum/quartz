#!/usr/bin/env python3
"""Admit completed frozen integration evidence after C07 durability finishes."""

from pathlib import Path
import hashlib, json, os, shutil, subprocess, time

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin157_teacher_cache_20261206")
D = ROOT / "docs/research/quartz_origin157_teacher_cache_20261206"
RUN = ROOT.parent / "quartz_origin157_teacher_cache_run_20261206"
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin157_backups")
STAGING = ROOT.parent / "quartz157_final_helpers_20261206"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
    os.replace(temp, path)


def copy_frozen(source, target):
    source = Path(source)
    target = Path(target)
    assert source.is_dir() and not source.is_symlink(), str(source)
    assert not target.is_symlink(), str(target)
    manifest = {}
    for p in sorted(source.rglob("*")):
        assert not p.is_symlink(), str(p)
        if not p.is_file():
            continue
        rel = p.relative_to(source)
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        before = p.stat()
        identity = sha(p)
        if dest.exists():
            assert sha(dest) == identity and dest.stat().st_size == before.st_size
        else:
            shutil.copy2(p, dest)
        after = p.stat()
        assert (before.st_size, before.st_mtime_ns) == (
            after.st_size,
            after.st_mtime_ns,
        )
        assert (
            sha(dest) == identity
            and dest.stat().st_mode & 0o777 == before.st_mode & 0o777
        )
        manifest[str(rel)] = {
            "sha256": identity,
            "bytes": before.st_size,
            "mode": before.st_mode & 0o777,
        }
    assert manifest, "empty completed evidence source"
    return {"source": str(source), "target": str(target), "members": manifest}


def main():
    pubs = [
        json.loads(line)
        for line in (BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
    ]
    p7 = next(p for p in pubs if p["stage"] == "C07")
    assert (
        p7["remote_verified"] == p7["head"]
        and sha(BACKUP / p7["manifest"]) == p7["manifest_sha256"]
    )
    green = ROOT.parent / "quartz157_pending_go_20261206/green_02"
    go_result = read(green / "RESULT157.json")
    assert (
        go_result["passed"] == 9
        and go_result["failed"] == 0
        and go_result["actual_binary_exit_code"] == 0
    )
    assert sha(green / "go_fixture157") == go_result["binary_sha256"]
    assert sha(green / "input.json") == go_result["input_sha256"]
    assert sha(ROOT / "src/games/go.rs") == go_result["source_go_sha256"]
    staged = read(STAGING / "HELPERS157.json")
    installed = []
    for rel, item in staged["files"].items():
        src = STAGING / rel
        dest = D / rel
        assert sha(src) == item["sha256"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.name + ".partial")
        shutil.copy2(src, temp)
        os.replace(temp, dest)
        assert sha(dest) == item["sha256"]
        installed.append({"path": str(dest), "sha256": item["sha256"]})
    go = copy_frozen(ROOT.parent / "quartz157_pending_go_20261206", RUN / "ko157")
    integrated = copy_frozen(
        ROOT.parent / "quartz157_pending_integration_20261206", RUN / "integration157"
    )
    receipts = list((RUN / "integration157").rglob("INTEGRATION157.json"))
    assert len(receipts) == 1
    receipt = read(receipts[0])
    binary = receipts[0].with_name("mcts_demo157")
    assert (
        receipt["status"] == "pass_scoped"
        and sha(binary) == receipt["binary"]["sha256"]
    )
    for source, identity in receipt["source_manifest"].items():
        assert sha(ROOT / source) == identity
    catalog = {
        "schema": "origin157_integrated_engine_catalog/v1",
        "status": "pass_scoped",
        "binary": {
            "path": str(binary),
            "sha256": sha(binary),
            "bytes": binary.stat().st_size,
        },
        "integration_receipt_path": str(receipts[0]),
        "integration_receipt_sha256": sha(receipts[0]),
        "source_manifest": receipt["source_manifest"],
        "historical_receipt_path_unchanged": receipt["path"],
        "scope": "corrected native semantics only; no retrospective campaign correction or strength claim",
    }
    write(D / "INTEGRATED_ENGINE157.json", catalog)
    target = RUN / "deployment157"
    target.mkdir(exist_ok=True)
    out = target / "CORRECTED_NATIVE_PROBE157.json"
    err = target / "CORRECTED_NATIVE_PROBE157.stderr.log"
    assert not out.exists(), "do not silently rerun a completed corrected CLI probe"
    cmd = [
        str(ROOT / "venv/bin/python"),
        str(D / "deploy157.py"),
        "search",
        "--lane",
        "gomoku7",
        "--label",
        "PC",
        "--seed",
        "1575101",
        "--history",
        "[]",
        "--logical",
        "16",
        "--engine",
        "corrected157",
    ]
    with out.open("x") as stdout, err.open("x") as stderr:
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            timeout=60,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    assert completed.returncode == 0, err.read_text()
    probe = read(out)
    assert (
        probe["engine"]["sha256"] == sha(binary) and probe["process"]["exit_code"] == 0
    )
    result = {
        "schema": "origin157_completed_evidence_materialization/v1",
        "status": "completed",
        "C07_head": p7["head"],
        "go": go,
        "integration": integrated,
        "installed_helpers": installed,
        "corrected_cli": {
            "command": cmd,
            "exit_code": completed.returncode,
            "output": str(out),
            "sha256": sha(out),
        },
        "source_sha256": sha(__file__),
        "pending_originals_retained_until_verified_backup": True,
    }
    write(RUN / "MATERIALIZATION157.json", result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "go_files": len(go["members"]),
                "integration_files": len(integrated["members"]),
                "new_engine_sha256": sha(binary),
                "cli_exit": completed.returncode,
                "receipt": str(RUN / "MATERIALIZATION157.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
