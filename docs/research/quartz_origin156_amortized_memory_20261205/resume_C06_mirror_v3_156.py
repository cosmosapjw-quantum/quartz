#!/usr/bin/env python3
"""Resume only the immutable original C06 mirror after incremental bulk staging."""

from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import sys
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
sys.path.insert(0, str(D))
import hot_backup156 as H


def main():
    assert __debug__ and len(sys.argv) == 2
    preseed_path = Path(sys.argv[1])
    assert (
        preseed_path.is_relative_to(OPS / "bulk_preseed156_v3")
        and preseed_path.name == "RESULT.json"
    )
    preseed_sha, _ = H.stable_sha(preseed_path)
    preseed = H.read_json_verified(preseed_path, preseed_sha)
    assert (
        preseed["status"]
        == "unpublished_portable_staging_barrier_and_incremental_readback_verified"
    )
    assert (
        preseed["source_sha256"]
        == H.stable_sha(D / "bulk_preseed/bulk_preseed_c06_v3_156.py")[0]
    )
    assert (
        preseed["publication_or_STATE_modified"] is False
        and preseed["mirror_invoked"] is False
    )
    assert preseed["schema"] == "origin156_C06_bulk_preseed/v3"
    assert (
        preseed["syncfs_calls"] == 1
        and preseed["source_CAS_covered_by_manifest"] == 19089
    )
    assert preseed["full_HOT_source_validation_deferred_to_original_H_mirror"] is True
    assert (
        preseed["inherited_plan_sha256"]
        == "26edba2f0afde3bc0529203ecbf114d7e340c17278d3669556f1ac11d2c63938"
    )
    assert (
        preseed["portable_source_sha256"]
        == H.stable_sha(D / "bulk_preseed/portable_stage156.py")[0]
    )
    assert preseed["scientific_files_deleted"] == []
    assert (
        preseed["direct_exclusive_targets_are_unpublished_until_original_mirror"]
        is True
    )
    streamed = set(preseed["source_CAS_stream_hashed"])
    deferred = set(preseed["source_CAS_deferred_to_original_mirror"])
    reused = set(preseed["destination_CAS_reused_published_C05"])
    fresh = set(preseed["destination_CAS_fully_hashed_after_barrier"])
    assert len(streamed) == preseed["source_CAS_fully_hashed"]
    assert not streamed & deferred and len(streamed | deferred) == 19089
    assert not reused & fresh and reused | fresh == streamed | deferred
    assert set(H.package(H.HOT)["sizes"]) == streamed | deferred
    assert H.load_state()["last_external_stage"] == "C05"
    assert (
        H.stable_sha(D / "MATHHARNESS156.json")[0]
        == "bd72613820bf1f059428941c7227fbc8c0f0a612555776c9090f3cef1e56ea34"
    )
    assert len((D / "STAGES156.jsonl").read_text().splitlines()) == 16
    assert H.git("rev-parse", "HEAD") == "3efec7673ddd1237363584f4b7b2a3d3f72d61bd"
    log = OPS / "C06_CHECKPOINT.log"
    dispatch = OPS / "C06_CHECKPOINT_DISPATCH.json"
    old = H.read_json_verified(dispatch)
    assert old["exit_code"] == 1 and old["error"] == "KeyboardInterrupt()"
    preserved = {}
    for path in (log, dispatch):
        digest, info = H.stable_sha(path)
        target = path.with_name(path.stem + "_attempt02" + path.suffix)
        assert not target.exists()
        path.rename(target)
        assert H.stable_sha(target)[0] == digest
        preserved[str(target)] = dict(sha256=digest, bytes=info["bytes"])
    started = time.monotonic()
    base = dict(
        helper_scope="portable_exclusive_staging_with_C05_exact_stat_reuse_and_new_unindexed_full_readback",
        action="resume_unchanged_original_mirror_C06_only",
        candidate_readmitted=False,
        checkpoint_repeated=False,
        preseed_receipt=str(preseed_path),
        preseed_sha256=preseed_sha,
        prior_interrupted_evidence=preserved,
        runner_sha256=H.stable_sha(Path(__file__))[0],
    )
    try:
        with log.open("x") as stream, redirect_stdout(stream), redirect_stderr(stream):
            H.mirror("C06")
            package = H.package(H.EXTERNAL)
            assert (
                H.load_state()["last_external_stage"]
                == package["latest"]["stage"]
                == "C06"
            )
            assert (
                package["latest"]["head"] == "3efec7673ddd1237363584f4b7b2a3d3f72d61bd"
            )
        value = dict(
            base,
            exit_code=0,
            publication=package["latest"],
            elapsed_wall_s=time.monotonic() - started,
            log_sha256=H.stable_sha(log)[0],
        )
    except BaseException as error:
        H.write_json(
            dispatch,
            dict(
                base,
                exit_code=1,
                error=repr(error),
                elapsed_wall_s=time.monotonic() - started,
                log_sha256=H.stable_sha(log)[0],
            ),
        )
        raise
    H.write_json(dispatch, value)
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
