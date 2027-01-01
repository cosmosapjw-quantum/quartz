#!/usr/bin/env python3
"""Origin162 (derived from attest161.py: identifiers 161 -> 162, parent 160 -> 161) final attestation after C10: records the portable package identity, the restore
check and the figure files, then commits, bundles (HEAD ^PARENT), writes a raw manifest,
pushes and removes the now-covered C10 bundle. Publication cost only.

usage: attest162.py ATTESTATION_INPUT.json
The input JSON is produced outside this script (package SHA-256, package verification,
figure SHA-256 list); it is copied into the research directory as FINAL_ATTESTATION162.json.
"""

import json
import shutil
import subprocess
import sys
import time

import common162 as C


def main(source):
    import fcntl

    with (C.ROOT.parent / ".quartz162_checkpoint.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cpu0, wall0 = time.process_time(), time.perf_counter()
        published = C.rows(C.BACKUP / "PUBLICATION162.jsonl")
        assert [p["stage"] for p in published] == C.ORDER, (
            "all twenty stages must be published first"
        )
        restore = C.read(C.BACKUP / "RESTORE162.json")
        assert (
            restore["stage"] == "C10"
            and restore["head_matches"]
            and not restore["raw_failures"]
        )
        value = dict(
            json.loads(open(source).read()),
            schema="origin162_final_attestation/v1",
            c10=published[-1],
            restore=restore,
        )
        C.write(C.D / "FINAL_ATTESTATION162.json", value)
        C.git("add", "--", str(C.D.relative_to(C.ROOT)))
        title = "research(origin162 FINAL): attestation of package, restore check and figures"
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
            schema="origin162_stage_backup/v1",
            stage="FINAL_ATTESTATION",
            head=head,
            tree=tree,
            parent=C.read(C.BACKUP / "BASE162.json"),
            bundle=bundle.name,
            bundle_sha256=C.sha(bundle),
            raw_files=files,
            readback=readback,
            stores={
                "origin162": str(C.BACKUP / "objects"),
                "parent161": str(C.PARENT_BACKUP / "objects"),
            },
        )
        C.write(manifest, record)
        C.sync_directory(C.BACKUP)
        C.git("push", "origin", "HEAD:refs/heads/" + C.BRANCH)
        assert C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0] == head
        # independent restore of the final bundle before any covered bundle is removed (Origin161 addition, kept)
        import restore_check162

        final_restore = restore_check162.main("FINAL_ATTESTATION")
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
            final_restore=dict(
                (k, final_restore[k])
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
            ),
            backup_cpu_seconds=time.process_time() - cpu0,
            backup_wall_seconds=time.perf_counter() - wall0,
            cost_scope="publication and backup only; not scientific computation",
        )
        C.append(C.BACKUP / "ATTESTATION162.jsonl", result)
        C.sync_directory(C.BACKUP)
        print("ATTEST162", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
