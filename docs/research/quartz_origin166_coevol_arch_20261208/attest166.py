#!/usr/bin/env python3
"""Origin166 final attestation after C10 closeout (publication/backup cost only)."""

import fcntl
import json
import subprocess
import sys
import time

import common166 as C


def main(source):
    with (C.ROOT.parent / ".quartz166_checkpoint.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cpu0, wall0 = time.process_time(), time.perf_counter()
        published = C.rows(C.BACKUP / "PUBLICATION166.jsonl")
        assert [p["stage"] for p in published] == C.ORDER, (
            "all twenty stages must be published first"
        )
        restore = C.read(C.BACKUP / "RESTORE166.json")
        assert (
            restore["stage"] == "C10"
            and restore["head_matches"]
            and not restore["raw_failures"]
        )
        value = dict(
            json.loads(open(source).read()),
            schema="origin166_final_attestation/v1",
            c10=published[-1],
            restore=restore,
        )
        C.write(C.D / "FINAL_ATTESTATION166.json", value)
        C.git("add", "--", str(C.D.relative_to(C.ROOT)))
        title = "research(origin166 FINAL): attestation of package, restore check and figures"
        if C.git("log", "-1", "--format=%s") != title:
            C.git("commit", "-m", title, "-m", C.TRAILER)
        head, tree = C.git("rev-parse", "HEAD"), C.git("rev-parse", "HEAD^{tree}")
        bundle = C.BACKUP / f"FINAL_ATTESTATION-{head[:12]}.bundle"
        if not bundle.exists():
            C.git("bundle", "create", str(bundle), "HEAD", "^" + C.PARENT)
        subprocess.run(
            ["git", "bundle", "verify", str(bundle)],
            cwd=C.ROOT,
            capture_output=True,
            check=True,
        )
        files, readback = C.snapshot_raw()
        manifest = C.BACKUP / "MANIFEST-FINAL_ATTESTATION.json"
        record = dict(
            schema="origin166_stage_backup/v1",
            stage="FINAL_ATTESTATION",
            head=head,
            tree=tree,
            parent=C.read(C.BACKUP / "BASE166.json"),
            bundle=bundle.name,
            bundle_sha256=C.sha(bundle),
            raw_files=files,
            readback=readback,
            stores={
                "origin166": str(C.BACKUP / "objects"),
                "parent165": str(C.PARENT_BACKUP / "objects"),
            },
        )
        C.write(manifest, record)
        C.sync_directory(C.BACKUP)
        C.git("push", "origin", "HEAD:refs/heads/" + C.BRANCH)
        assert C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0] == head
        import restore_check166

        final_restore = restore_check166.main("FINAL_ATTESTATION")
        assert (
            final_restore["head_matches"]
            and not final_restore["raw_failures"]
            and final_restore["all_prior_heads_covered"]
        )
        removed = []
        for prior in published:
            old = C.BACKUP / prior["bundle"]
            if old.exists():
                assert C.sha(old) == prior["bundle_sha256"]
                subprocess.run(
                    ["git", "merge-base", "--is-ancestor", prior["head"], head],
                    cwd=C.ROOT,
                    check=True,
                )
                old.unlink()
                removed.append(old.name)
        result = dict(
            stage="FINAL_ATTESTATION",
            head=head,
            tree=tree,
            remote_verified=head,
            bundle=bundle.name,
            bundle_sha256=record["bundle_sha256"],
            manifest=manifest.name,
            manifest_sha256=C.sha(manifest),
            raw_files=len(files),
            deferred=readback["deferred_active_files"],
            removed_covered_bundles=removed,
            final_restore={
                k: final_restore[k]
                for k in (
                    "restored_head",
                    "restored_tree",
                    "head_matches",
                    "raw_files",
                    "raw_bytes",
                    "raw_failures",
                    "remaining_bundles",
                    "all_prior_heads_covered",
                    "cost",
                )
            },
            backup_cpu_seconds=time.process_time() - cpu0,
            backup_wall_seconds=time.perf_counter() - wall0,
            cost_scope="publication and backup only; not scientific computation",
        )
        C.append(C.BACKUP / "ATTESTATION166.jsonl", result)
        C.sync_directory(C.BACKUP)
        print("ATTEST166", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
