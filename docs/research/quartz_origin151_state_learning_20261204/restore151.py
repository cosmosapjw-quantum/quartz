"""Restore a completed cumulative Origin151 checkpoint into an isolated temp repo."""

import argparse, json, hashlib, subprocess, tempfile, shutil, time
from pathlib import Path
from common151 import ROOT, RUN, D, BACKUP, BASE, read, write, sha


def run(*cmd, cwd=None):
    return subprocess.check_output(
        list(cmd), cwd=cwd, text=True, stderr=subprocess.STDOUT
    ).strip()


def restore(stage):
    mpath = BACKUP / ("MANIFEST-" + stage + ".json")
    m = read(mpath)
    bundle = BACKUP / m["bundle"]
    assert sha(bundle) == m["bundle_sha"]
    unique = set(m["data"].values())
    byte_count = 0
    for h in unique:
        p = BACKUP / "objects" / h
        assert sha(p) == h
        byte_count += p.stat().st_size
    # Delta bundle intentionally requires immutable base; earlier-cycle backups and remote remain preserved.
    started = time.time()
    with tempfile.TemporaryDirectory(
        prefix="quartz151-restore-", dir=ROOT.parent
    ) as tmp:
        root = Path(tmp) / "repo"
        root.mkdir()
        run("git", "init", "-q", str(root))
        run("git", "fetch", "--no-tags", "--depth=1", str(ROOT), BASE, cwd=root)
        run("git", "update-ref", "refs/heads/base", BASE, cwd=root)
        run("git", "bundle", "verify", str(bundle), cwd=root)
        run("git", "fetch", "--no-tags", str(bundle), "HEAD", cwd=root)
        run("git", "checkout", "--detach", "--force", "FETCH_HEAD", cwd=root)
        assert run("git", "rev-parse", "HEAD", cwd=root) == m["head"]
        tree = run("git", "rev-parse", "HEAD^{tree}", cwd=root)
        assert tree == m["tree"]
        run("git", "fsck", "--connectivity-only", "--no-reflogs", cwd=root)
        assert (
            sha(root / D.relative_to(ROOT) / "MATHHARNESS151.json")
            == m["mathharness_sha"]
        )
        copied = 0
        models = 0
        data = Path(tmp) / "data"
        for rel, h in m["data"].items():
            p = Path(rel)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe restore path")
            q = data / p
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BACKUP / "objects" / h, q)
            assert sha(q) == h
            copied += 1
            if q.suffix in (".pt", ".pth", ".bin") and (
                "model" in rel.lower() or "checkpoint" in rel.lower()
            ):
                models += 1
        out = {
            "status": "implementation_verified",
            "stage": stage,
            "head": m["head"],
            "tree": tree,
            "bundle": bundle.name,
            "bundle_sha256": m["bundle_sha"],
            "manifest_sha256": sha(mpath),
            "required_base": BASE,
            "base_source": "isolated shallow fetch from retained repository; delta is not standalone",
            "cas_objects_checked": len(unique),
            "data_paths_restored": copied,
            "restored_model_named_paths": models,
            "unique_data_bytes": byte_count,
            "mathharness_sha256": m["mathharness_sha"],
            "elapsed_s": time.time() - started,
            "tests": [
                "bundle prerequisites verified",
                "isolated exact HEAD/tree checkout",
                "git connectivity",
                "every CAS digest",
                "every materialized data path",
                "harness identity",
            ],
            "not_verified": [
                "Dropbox cloud synchronization",
                "new independent rerun of every restored training job",
            ],
        }
    write(BACKUP / ("READBACK-" + stage + ".json"), out)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    a = p.parse_args()
    restore(a.stage)
