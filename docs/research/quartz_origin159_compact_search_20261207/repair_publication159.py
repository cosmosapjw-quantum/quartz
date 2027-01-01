#!/usr/bin/env python3
"""Repair the Origin159 publication ledger after overlapping checkpoint invocations.

Incident: stage checkpoints R07, R08 and R09 were launched before the previous one had
finished. R07 and R08 committed, bundled and wrote their manifests, but their remote
equality assertion failed because the next stage's commit had already been pushed;
R09 then published. The remote branch head contains R07 and R08 as ancestors.

The original ledger bytes are preserved; the repaired ledger lists stages in order and
marks R07/R08 as 'remote_verified_as_ancestor'. No commit, bundle or raw object is
rewritten.
"""

import json
import shutil
import subprocess

import common159 as C


def main():
    ledger = C.BACKUP / "PUBLICATION159.jsonl"
    original = C.BACKUP / "PUBLICATION159.race_original.jsonl"
    if not original.exists():
        shutil.copyfile(ledger, original)
    rows = C.rows(original)
    by_stage = {r["stage"]: r for r in rows}
    remote = C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0]
    C.git("fetch", "origin", "refs/heads/" + C.BRANCH)
    repaired = []
    for stage in C.ORDER:
        if stage in by_stage:
            repaired.append(by_stage[stage])
            continue
        manifest = C.BACKUP / f"MANIFEST-{stage}.json"
        if not manifest.exists():
            break
        value = C.read(manifest)
        bundle = C.BACKUP / value["bundle"]
        assert C.sha(bundle) == value["bundle_sha256"], "bundle bytes changed"
        subprocess.run(
            ["git", "bundle", "verify", str(bundle)],
            cwd=C.ROOT,
            capture_output=True,
            check=True,
        )
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", value["head"], remote],
            cwd=C.ROOT,
            check=True,
        )
        repaired.append(
            {
                "stage": stage,
                "head": value["head"],
                "tree": value["tree"],
                "remote_verified": "ancestor_of:" + remote,
                "bundle": value["bundle"],
                "bundle_sha256": value["bundle_sha256"],
                "manifest": manifest.name,
                "manifest_sha256": C.sha(manifest),
                "raw_files": len(value["raw_files"]),
                "raw_bytes": sum(x["bytes"] for x in value["raw_files"].values()),
                "readback": value["readback"],
                "removed_duplicate_cumulative_bundles": [],
                "repair": "overlapping checkpoint invocations; remote equality assertion failed after "
                "a later stage was pushed; published as ancestor of the remote head",
                "cost_scope": "publication and backup only; not scientific computation",
            }
        )
    stages = [r["stage"] for r in repaired]
    assert stages == C.ORDER[: len(stages)] and set(stages) == set(by_stage) | set(
        stages
    )
    temporary = ledger.with_name(ledger.name + ".partial")
    temporary.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in repaired
        )
    )
    temporary.replace(ledger)
    C.sync_directory(C.BACKUP)
    record = {
        "schema": "origin159_publication_repair/v1",
        "remote_head": remote,
        "original_ledger_sha256": C.sha(original),
        "repaired_ledger_sha256": C.sha(ledger),
        "repaired_stages": [r["stage"] for r in repaired if "repair" in r],
        "ordered_stages": stages,
        "failure_class": "implementation (orchestration): checkpoint lacked a mutual-exclusion lock",
        "correction": "common159.checkpoint now holds an exclusive flock on a local lock file (ROOT.parent/.quartz159_checkpoint.lock)",
    }
    C.write(C.D / "PUBLICATION_REPAIR159.json", record)
    print("REPAIRED159", json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
