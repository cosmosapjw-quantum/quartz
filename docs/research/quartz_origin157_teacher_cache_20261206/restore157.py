#!/usr/bin/env python3
"""Independent backup-only source/data/probe restore, plus full CAS readback."""

import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from common157 import BACKUP, ROOT, RUN, BASE, read, write, sha

RESTORE = RUN.parent / "quartz157_independent_restore_20261206"


def run(command, cwd=None, **kwargs):
    p = subprocess.run(command, cwd=cwd, capture_output=True, text=True, **kwargs)
    if p.returncode:
        raise RuntimeError((command, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout.strip()


class HashedReader:
    def __init__(self, stream):
        self.stream = stream
        self.h = hashlib.sha256()
        self.n = 0

    def read(self, n=-1):
        b = self.stream.read(n)
        self.h.update(b)
        self.n += len(b)
        return b


def restore_base():
    info = read(BACKUP / "BASE157.json")
    receipt = RESTORE / "BASE_RESTORE157.json"
    if receipt.exists():
        old = read(receipt)
        archive = BACKUP / info["archive"]
        assert old["archive_sha256"] == info["sha256"]
        assert (
            archive.stat().st_size == info["bytes"] and sha(archive) == info["sha256"]
        )
        for name, x in old["selected"].items():
            assert sha(RESTORE / "base" / name) == x["sha256"]
        return old
    dest = RESTORE / "base"
    dest.mkdir(parents=True, exist_ok=False)
    observed = {}
    selected = {}
    manifest = None
    w0 = time.perf_counter_ns()
    archive = BACKUP / info["archive"]
    with archive.open("rb") as raw:
        stream = HashedReader(raw)
        with tarfile.open(fileobj=stream, mode="r|gz") as tf:
            for member in tf:
                path = PurePosixPath(member.name)
                assert (
                    not path.is_absolute()
                    and ".." not in path.parts
                    and member.isfile()
                ), member.name
                f = tf.extractfile(member)
                assert f is not None
                if member.name == "MANIFEST156.json":
                    manifest = json.loads(f.read())
                    continue
                keep = (
                    member.name.startswith("active156/data/")
                    or member.name
                    in (
                        "active156/EXCLUSION157.json",
                        "active156/NEXT157_DEPENDENCY_INDEX.json",
                    )
                    or member.name.endswith(".bundle")
                )
                target = dest.joinpath(*path.parts)
                if keep:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    out = target.open("xb")
                else:
                    out = None
                h = hashlib.sha256()
                count = 0
                try:
                    for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                        h.update(block)
                        count += len(block)
                        if out:
                            out.write(block)
                finally:
                    if out:
                        out.close()
                        target.chmod(member.mode)
                assert count == member.size
                item = {"sha256": h.hexdigest(), "bytes": count, "mode": member.mode}
                observed[member.name] = item
                if keep:
                    assert sha(target) == item["sha256"]
                    selected[member.name] = item
        for _ in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            pass
        assert stream.n == info["bytes"] and stream.h.hexdigest() == info["sha256"]
    assert manifest is not None
    declared = {x["archive_path"]: x for x in manifest["members"]}
    assert set(declared) == set(observed)
    for name, item in observed.items():
        assert all(item[k] == declared[name][k] for k in ("sha256", "bytes", "mode")), (
            name
        )
    bundles = [
        dest / x["archive_path"]
        for x in manifest["members"]
        if x["role"] == "git_bundle"
    ]
    assert bundles and all(p.is_file() for p in bundles)
    repo = RESTORE / "repo"
    repo.mkdir(exist_ok=False)
    run(["git", "init", "-q"], repo)
    for bundle in bundles:
        run(["git", "fetch", "--quiet", str(bundle), "+refs/*:refs/*"], repo)
    assert run(["git", "cat-file", "-t", BASE], repo) == "commit"
    result = {
        "schema": "origin157_base_restore/v1",
        "archive_sha256": info["sha256"],
        "all_archive_members_hashed": len(observed),
        "all_archive_member_bytes": sum(x["bytes"] for x in observed.values()),
        "selected": selected,
        "git_base_present": BASE,
        "restored_from_live_source": False,
        "wall_ns": time.perf_counter_ns() - w0,
    }
    write(receipt, result)
    return result


def restore_stage(stage):
    base = restore_base()
    manifest = read(BACKUP / f"MANIFEST-{stage}.json")
    bundle = BACKUP / manifest["bundle"]
    assert sha(bundle) == manifest["bundle_sha256"]
    repo = RESTORE / "repo"
    run(["git", "bundle", "verify", str(bundle)], repo)
    run(["git", "fetch", "--quiet", str(bundle), "HEAD"], repo)
    run(["git", "checkout", "--detach", "-f", manifest["head"]], repo)
    assert run(["git", "rev-parse", "HEAD^{tree}"], repo) == manifest["tree"]
    d = repo / "docs/research/quartz_origin157_teacher_cache_20261206"
    assert sha(__file__) == sha(d / "restore157.py"), (
        "live restore helper differs from published source"
    )
    raw = RESTORE / "raw157"
    raw.mkdir(exist_ok=True)
    copied = []
    total = 0
    # Hash every object retained by every stage, including superseded failures/caches.
    objects = [
        obj
        for obj in sorted((BACKUP / "objects").iterdir())
        if len(obj.name) == 64 and obj.is_file()
    ]
    publications = [
        json.loads(line)
        for line in (BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
    ]
    assert (
        publications[-1]["stage"] == stage
        and publications[-1]["head"] == manifest["head"]
    )
    required = {}
    for publication in publications:
        path = BACKUP / publication["manifest"]
        assert sha(path) == publication["manifest_sha256"]
        for item in read(path)["raw_files"].values():
            if item["sha256"] in required:
                assert required[item["sha256"]] == item["bytes"]
            required[item["sha256"]] = item["bytes"]
    inventory = [{"sha256": obj.name, "bytes": obj.stat().st_size} for obj in objects]
    present = {item["sha256"]: item["bytes"] for item in inventory}
    assert all(present.get(identity) == size for identity, size in required.items()), (
        "a retained manifest object is absent or truncated"
    )
    inventory_digest = hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    def verify_object(obj):
        assert sha(obj) == obj.name
        return obj.stat().st_size

    readback_bytes = 0
    readback_started = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for size in pool.map(verify_object, objects):
            total += 1
            readback_bytes += size
            if total % 512 == 0 or total == len(objects):
                print(
                    json.dumps(
                        {
                            "phase": "all_object_readback",
                            "verified": total,
                            "total": len(objects),
                            "bytes": readback_bytes,
                            "wall_ns": time.perf_counter_ns() - readback_started,
                        }
                    ),
                    flush=True,
                )
    for name, item in manifest["raw_files"].items():
        p = PurePosixPath(name)
        assert not p.is_absolute() and ".." not in p.parts
        keep = (
            name.startswith("budget157/")
            or name == "learning157/PANEL157.json"
            or name.startswith("learning157/models/")
            or name.startswith("learning157/teachers/")
            or name.startswith("learning157/fits/")
            or name.startswith("shadow157/")
            and (
                name.endswith("allocation157") or name.endswith("SAMPLER_BUILD157.json")
            )
            or name.endswith("quartz_async_credit_fixture")
            or name.startswith("integration157/")
            and name.endswith(
                ("mcts_demo157", "INTEGRATION157.json", "GO_SNAPBACK_INPUT157.json")
            )
            or name.startswith("ko157/green_02/")
            and name.endswith(("go_fixture157", "input.json", "RESULT157.json"))
            or name.startswith("learning157/gradients/gomoku7/1575101/")
            and name.endswith(("gradients.npz", "acceptance.json", "receipt.json"))
        )
        if not keep:
            continue
        dest = raw.joinpath(*p.parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BACKUP / "objects" / item["sha256"], dest)
        dest.chmod(item["mode"])
        assert sha(dest) == item["sha256"]
        copied.append(name)
    probe = RESTORE / "probe.py"
    shutil.copyfile(d / "restore_probe157.py", probe)
    assert sha(probe) == sha(d / "restore_probe157.py")
    output = run(
        [
            str(ROOT / "venv/bin/python"),
            str(probe),
            str(repo),
            str(RESTORE / "base"),
            str(raw),
        ],
        cwd=repo,
        timeout=90,
    )
    result = {
        "schema": "origin157_backup_only_restore/v1",
        "stage": stage,
        "head": manifest["head"],
        "tree": manifest["tree"],
        "base_archive": base["archive_sha256"],
        "manifest_sha256": sha(BACKUP / f"MANIFEST-{stage}.json"),
        "bundle_sha256": sha(bundle),
        "all_retained_manifest_objects_present": True,
        "required_manifest_objects": len(required),
        "cas_inventory_sha256": inventory_digest,
        "cas_objects_all_readback": total,
        "cas_bytes_all_readback": readback_bytes,
        "raw_members_restored": copied,
        "probe": json.loads(output),
        "runtime_dependency": "same installed CPython/Torch/system libraries; scientific source, models, native binaries, engine assets and gradients read only from restored backups",
        "source_script_sha256": sha(__file__),
        "probe_script_sha256": sha(probe),
        "status": "completed",
    }
    write(RESTORE / f"RESTORE-{stage}.json", result)
    write(RUN / f"RESTORE_{stage}157.json", result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("probe", "raw_members_restored")
            },
            sort_keys=True,
        )
    )
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage")
    x = a.parse_args()
    restore_stage(x.stage)
