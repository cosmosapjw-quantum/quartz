"""Two temporary-file checks of the exact reviewed deletion/exception AST only.

Full C10/ownership preflight is outside this fixture. No production paths are
used. Original A/H receipt and file operations run on temporary files.
"""

from pathlib import Path
import ast
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from unittest.mock import patch

BASE = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(BASE / "storage_agent/archive_cleanup"),
    str(BASE / "storage_agent"),
]
import cleanup_readiness_archive156 as A
import cleanup_hot_backup156 as C
import hot_backup156 as H

EXPECTED = "4431b5f116b2f8d61d72fc3dcf07fd88c6a682da5d01a49def87bc0012bacad7"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = BASE / "cleanup_interrupted_partial156.py"
    assert sha(source) == EXPECTED
    tree = ast.parse(source.read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    start = next(
        i
        for i, n in enumerate(function.body)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "before" for t in n.targets)
        and isinstance(n.value, ast.Constant)
        and n.value.value is None
    )
    nodes = function.body[start : start + 2]
    assert isinstance(nodes[1], ast.Try)
    segment = ast.Module(body=nodes, type_ignores=[])
    code = compile(segment, str(source), "exec")
    results = []
    for case in (
        "post_unlink_directory_fsync_failure",
        "external_after_receipt_copy_failure",
    ):
        with tempfile.TemporaryDirectory(prefix="partial-cleanup-failure156-") as temp:
            root = Path(temp)
            ops = root / "ops"
            ext = root / "external"
            ops.mkdir()
            ext.mkdir()
            target = (
                ext / "bulk_preseed156_quarantine/C06-fixture/objects/fixture.partial"
            )
            target.parent.mkdir(parents=True)
            target.write_bytes(b"exact duplicate fixture bytes")
            canonical = ext / "objects/fixture"
            canonical.parent.mkdir()
            canonical.write_bytes(target.read_bytes())
            target_stat = H.stamp(target)
            canonical_stat = H.stamp(canonical)
            readback_path = ext / "READBACK-C10.json"
            readback_path.write_bytes(b"fixture preflight boundary only\n")
            publication = ext / "PUBLICATION156.jsonl"
            publication.write_bytes(b"fixture preflight boundary only\n")
            local = ops / "interrupted_partial_cleanup156/C10-fixture"
            local.mkdir(parents=True)
            external = ext / "supplemental_partial_cleanup156/C10-fixture"
            external.mkdir(parents=True)
            evidence = {
                "schema": "origin156_interrupted_partial_cleanup/v1",
                "status": "verified_before_delete",
                "removed_paths": [],
            }
            values = {
                "A": A,
                "C": C,
                "H": H,
                "os": os,
                "time": time,
                "local": local,
                "external": external,
                "evidence": evidence,
                "readback_path": readback_path,
                "readback_sha": sha(readback_path),
                "package": {"publication_sha": sha(publication)},
                "target": target,
                "target_stat": target_stat,
                "canonical": canonical,
                "canonical_stat": canonical_stat,
                "parent_identity": A.directory(target.parent),
            }
            real_sync = os.fsync
            real_copy = H.copy_verified

            def sync(fd):
                if (
                    case == "post_unlink_directory_fsync_failure"
                    and not target.exists()
                    and Path(os.readlink("/proc/self/fd/" + str(fd))) == target.parent
                ):
                    raise OSError("injected post-unlink parent fsync failure")
                return real_sync(fd)

            def copied(src, dst, *args, **kwargs):
                if (
                    case == "external_after_receipt_copy_failure"
                    and Path(src).name == "AFTER_DELETE.json"
                ):
                    raise OSError("injected external AFTER receipt copy failure")
                return real_copy(src, dst, *args, **kwargs)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(A, "OPS", ops))
                stack.enter_context(patch.object(H, "EXTERNAL", ext))
                stack.enter_context(
                    patch.object(
                        C, "process_references", return_value={"observed_users": []}
                    )
                )
                stack.enter_context(patch.object(os, "fsync", side_effect=sync))
                stack.enter_context(
                    patch.object(H, "copy_verified", side_effect=copied)
                )
                try:
                    exec(code, values)
                except OSError as error:
                    assert str(error).startswith("injected ")
                else:
                    raise AssertionError("injected failure must propagate")
            failure = json.loads((local / "FAILURE.json").read_bytes())
            assert failure["status"] == "failed_after_delete" and failure[
                "removed_paths"
            ] == [str(target)]
            assert failure["target_path_exists"] is False and not target.exists()
            assert (
                H.stamp(canonical) == canonical_stat
                and canonical.read_bytes() == b"exact duplicate fixture bytes"
            )
            assert (local / "BEFORE_DELETE.json").read_bytes() == (
                external / "BEFORE_DELETE.json"
            ).read_bytes()
            assert not (external / "AFTER_DELETE.json").exists()
            assert (local / "AFTER_DELETE.json").exists() == (
                case == "external_after_receipt_copy_failure"
            )
            results.append(
                {
                    "case": case,
                    "status": "verified",
                    "failure_receipt": failure,
                    "canonical_bytes_and_stat_preserved": True,
                    "both_BEFORE_copies_byte_identical": True,
                    "local_AFTER_exists": (local / "AFTER_DELETE.json").exists(),
                }
            )
    assert sha(source) == EXPECTED
    record = {
        "schema": "origin156_partial_cleanup_failure_checks/v1",
        "status": "two_focused_failure_boundaries_verified",
        "source_sha256": EXPECTED,
        "fixture_sha256": sha(__file__),
        "exact_deletion_AST_sha256": hashlib.sha256(
            ast.dump(segment).encode()
        ).hexdigest(),
        "fixtures_run": len(results),
        "results": results,
        "scope": "Exact main() BEFORE-through-AFTER try/except AST, actual temporary file deletion and A/H receipts; full C10/digest/ownership preflight and mount independence not executed",
        "production_remote_calls": 0,
        "production_files_modified": 0,
    }
    (BASE / "native_agent/PARTIAL_CLEANUP_FAILURE_CHECKS156.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": record["status"],
                "fixtures_run": len(results),
                "source_sha256": EXPECTED,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
