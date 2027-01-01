#!/usr/bin/env python3
"""Resume the verified V2 plan with exclusive, unpublished portable staging.

No rename/hardlink fallback, publication, STATE update or candidate admission.
Unchanged original H.mirror(C06) remains mandatory after this helper succeeds.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hot_backup156 as H
import cleanup_hot_backup156 as C
import bulk_preseed_c06_v2_156 as V2
import portable_stage156 as P

OPS = H.ROOT.parent / "quartz_origin156_operations_20261205"
V2_AUDIT = OPS / "bulk_preseed156_v2/C06-1796453940755797619"
PLAN_SHA = "26edba2f0afde3bc0529203ecbf114d7e340c17278d3669556f1ac11d2c63938"
V2_RESULT_SHA = "3f2600e0efddc62f9c1f51c47592f86daf7e41140ae66652c7fc37f1fa60c1d2"
V2_JOURNAL_SHA = "64d75cf8a4ea8e050277255104144729efe2aa5727377f03ce9373b718744d82"
FAILURE_SHA = "6e998ec45ac2a0e626dd49daa32f5143b2baf530d12b66bac9c38f0e40299402"
V2_SOURCE_SHA = "fc218544d1ba0ea1064d52f294385da2d042ba2c444784461ad38cf1f1faaee4"
PORTABLE_SHA = "2635e0d30e74d8b8279ae778c2cc1fbc7e9574eae74cc96004fc4365317b8b3d"
SUCCESS = "unpublished_portable_staging_barrier_and_incremental_readback_verified"


def progress(phase, **fields):
    print(json.dumps(dict(phase=phase, **fields), sort_keys=True), flush=True)


def authority(plan):
    V2.fixed_sources()
    H.need(H.stable_sha(Path(V2.__file__))[0] == V2_SOURCE_SHA, "V2 source changed")
    H.need(H.stable_sha(Path(P.__file__))[0] == PORTABLE_SHA, "portable source changed")
    initial = plan["context"]
    for name, value in initial["directories"].items():
        H.need(V2.directory(Path(name)) == value, "authority directory changed")
    H.need(
        H.stable_sha(H.OPS / "STATE156.json")[0] == initial["state_sha256"],
        "STATE changed",
    )
    H.need(
        H.stable_sha(H.EXTERNAL / "PUBLICATION156.jsonl")[0]
        == initial["external_publication_sha256"],
        "external publication changed",
    )
    H.need(
        H.stable_sha(H.HOT / "PUBLICATION156.jsonl")[0]
        == initial["hot_publication_sha256"],
        "HOT publication changed",
    )
    H.need(
        H.stable_sha(H.D / "MATHHARNESS156.json")[0]
        == "bd72613820bf1f059428941c7227fbc8c0f0a612555776c9090f3cef1e56ea34",
        "harness changed",
    )
    H.need(
        len((H.D / "STAGES156.jsonl").read_text().splitlines()) == 16,
        "stage count changed",
    )
    H.verify_remote(initial["latest"])
    return initial


def inherited_plan():
    proof = H.read_json_verified(OPS / "C06_V2_NO_MOVE_FAILURE156.json", FAILURE_SHA)
    H.need(
        proof["schema"] == "origin156_v2_no_move_failure/v1"
        and proof["original_partial_identity_unchanged"] is True
        and proof["staged_files"] == 0
        and proof["completed_quarantines"] == 0
        and proof["deleted_files"] == [],
        "V2 no-move proof differs",
    )
    for pid in proof["owned_writers_exited"]:
        H.need(not Path("/proc", str(pid)).exists(), "recorded V2 owner PID exists")
    for name, identity in proof["identities"].items():
        H.need(
            H.stable_sha(Path(name))[0] == identity["sha256"],
            "preserved V2 evidence changed",
        )
    old = H.read_json_verified(V2_AUDIT / "RESULT.json", V2_RESULT_SHA)
    H.need(
        old["schema"] == "origin156_C06_bulk_preseed/v2"
        and old["source_sha256"] == V2_SOURCE_SHA
        and old["plan_sha256"] == PLAN_SHA
        and old["staged"] == old["quarantined"] == old["verified"] == []
        and old["syncfs_calls"] == 0
        and old["error"] == "OSError(22, 'renameat2 NOREPLACE failed')"
        and old["publication_or_STATE_modified"] is False
        and old["mirror_invoked"] is False,
        "failed V2 boundary differs",
    )
    H.need(
        H.stable_sha(V2_AUDIT / "JOURNAL.jsonl")[0] == V2_JOURNAL_SHA,
        "V2 journal changed",
    )
    events = [
        json.loads(x) for x in (V2_AUDIT / "JOURNAL.jsonl").read_text().splitlines()
    ]
    H.need(
        [x["event"] for x in events] == ["quarantine_intent", "final"],
        "V2 had further side effects",
    )
    plan = H.read_json_verified(V2_AUDIT / "PLAN.json", PLAN_SHA)
    H.need(
        plan["context"] == proof["publication_and_STATE_unchanged"],
        "plan authority differs from no-move proof",
    )
    rows = plan["rows"]
    H.need(
        len(rows) == 19140 and len({r["relative"] for r in rows}) == len(rows),
        "plan row coverage differs",
    )
    cas = {r["sha256"] for r in rows if r["kind"] == "CAS"}
    H.need(len(cas) == 19089, "plan CAS coverage differs")
    for row in rows:
        relative = str(H.safe(row["relative"]))
        H.need(
            row["source"] == str(H.HOT / relative)
            and row["destination"] == str(H.EXTERNAL / relative),
            "plan path differs",
        )
        H.need(
            row["kind"] in ("CAS", "metadata")
            and row["action"]
            in ("copy_absent", "reuse_published_C05", "verified_existing_fresh"),
            "unknown plan row",
        )
        if row["kind"] == "CAS":
            H.need(relative == "objects/" + row["sha256"], "CAS address differs")
        H.need(
            type(row["bytes"]) is int
            and row["bytes"] >= 0
            and row["source_stat"]["bytes"] == row["bytes"],
            "plan size differs",
        )
    H.need(
        len(plan["partials"]) == 1
        and events[0]["value"]["relative"] == plan["partials"][0]["relative"],
        "partial coverage differs",
    )
    H.need(
        not V2.exists(Path(events[0]["value"]["destination"])),
        "failed V2 quarantine target appeared",
    )
    return plan, proof


def validate_snapshot(plan):
    initial = authority(plan)
    state = H.read_json_verified(H.OPS / "STATE156.json", initial["state_sha256"])
    reused = {r["sha256"] for r in plan["rows"] if r["action"] == "reuse_published_C05"}
    H.need(
        reused == set(state["external_cas_stats"]),
        "published C05 stat reuse coverage differs",
    )
    progress("checking_saved_plan_stats", rows=len(plan["rows"]))
    for index, row in enumerate(plan["rows"], 1):
        H.need(
            H.stamp(Path(row["source"])) == row["source_stat"],
            "HOT source changed since verified V2 plan",
        )
        target = Path(row["destination"])
        if row["action"] == "copy_absent":
            H.need(not V2.exists(target), "planned absent destination appeared")
        else:
            H.need(
                H.stamp(target) == row["destination_stat"],
                "existing destination changed since verified V2 plan",
            )
            if row["action"] == "reuse_published_C05":
                H.need(
                    row["destination_stat"]
                    == row["C05_state_stat"]
                    == state["external_cas_stats"][row["sha256"]],
                    "published stat differs",
                )
        if index % 1000 == 0:
            progress("checking_saved_plan_stats", files=index)
    H.need(
        V2.active_partials() == {r["relative"] for r in plan["partials"]},
        "active partial coverage changed",
    )
    partial = plan["partials"][0]
    digest, info = H.stable_sha(Path(partial["source"]))
    H.need(
        digest == partial["sha256"] and info == partial["before"],
        "owned partial changed",
    )
    V2.owned_inputs()
    V2.v1_stop_proof(initial, prewrite=False)
    users = V2.quiescence()
    return initial, users


def run():
    started, wall, cpu = time.time_ns(), time.perf_counter(), time.process_time()
    progress("loading_verified_failed_V2_plan")
    plan, proof = inherited_plan()
    initial, users = validate_snapshot(plan)
    base = OPS / "bulk_preseed156_v3"
    H.need(not V2.exists(base), "V3 attempt already exists; diagnose before any retry")
    base.mkdir()
    audit = base / ("C06-" + str(started))
    audit.mkdir()
    V2.create_json(
        audit / "PLAN.json",
        dict(
            schema="origin156_portable_saved_plan_resume/v1",
            context=initial,
            inherited_plan=dict(path=str(V2_AUDIT / "PLAN.json"), sha256=PLAN_SHA),
            no_move_proof=dict(
                path=str(OPS / "C06_V2_NO_MOVE_FAILURE156.json"), sha256=FAILURE_SHA
            ),
            rows=len(plan["rows"]),
            process_check=users,
            unchanged_stat_reuse_scope="prior V2 full-verified metadata/existing destination snapshot; unpublished objects are fully read after the global barrier",
            mandatory_later_validation="unchanged original H.mirror(C06) full HOT source validation and final full external restore",
        ),
    )
    for path in V2.ancestry(audit, OPS):
        V2.fsync_directory(path)
    result = dict(
        schema="origin156_C06_bulk_preseed/v3",
        status="started",
        source_sha256=H.stable_sha(Path(__file__))[0],
        portable_source_sha256=PORTABLE_SHA,
        started_unix_ns=started,
        inherited_plan_sha256=PLAN_SHA,
        plan_sha256=H.stable_sha(audit / "PLAN.json")[0],
        staged=[],
        quarantined=[],
        verified=[],
        bulk_canonical_per_file_external_fsync=False,
        owned_partial_file_fsync_completed=False,
        syncfs_calls=0,
        publication_or_STATE_modified=False,
        mirror_invoked=False,
        scientific_files_deleted=[],
        relocated_partial_source_paths=[],
        direct_exclusive_targets_are_unpublished_until_original_mirror=True,
        full_HOT_source_validation_deferred_to_original_H_mirror=True,
        final_authority="unchanged original H.mirror(C06), not this unpublished staging receipt",
    )
    touched = {H.EXTERNAL}
    checked = {}
    with (audit / "JOURNAL.jsonl").open("x") as journal:
        V2.fsync_directory(audit)

        def event(kind, value):
            journal.write(
                json.dumps(
                    dict(event=kind, value=value), sort_keys=True, allow_nan=False
                )
                + "\n"
            )
            journal.flush()
            os.fsync(journal.fileno())

        try:
            partial = plan["partials"][0]
            target = H.EXTERNAL / V2.QUARANTINE / audit.name / partial["relative"]
            V2.ensure_parent(target, touched)
            touched.update(V2.ancestry(Path(partial["source"]).parent, H.EXTERNAL))
            item = P.quarantine_owned_partial(
                H,
                Path(partial["source"]),
                target,
                partial["sha256"],
                partial["before"],
                emit=event,
            )
            result["owned_partial_file_fsync_completed"] = item["file_fsync_performed"]
            result["quarantined"].append(
                dict(
                    **partial,
                    destination=str(target),
                    after=H.stamp(target),
                    relocation=item,
                    inode_preserved=False,
                    independent_copy=True,
                )
            )
            result["relocated_partial_source_paths"].append(partial["source"])
            for index, row in enumerate(plan["rows"], 1):
                if row["action"] == "copy_absent":
                    V2.ensure_parent(Path(row["destination"]), touched)
                    event("copy_intent", row)
                    copied = P.stage_direct(
                        H,
                        Path(row["source"]),
                        Path(row["destination"]),
                        row["sha256"],
                        row["source_stat"],
                        emit=event,
                    )
                    result["staged"].append(
                        dict(
                            relative=row["relative"],
                            destination=row["destination"],
                            sha256=row["sha256"],
                            bytes=row["bytes"],
                            stat=H.stamp(Path(row["destination"])),
                            portable_receipt=copied,
                        )
                    )
                if index % 500 == 0:
                    progress(
                        "unpublished_portable_staging",
                        files=index,
                        copied=len(result["staged"]),
                    )
            H.need(not V2.active_partials(), "active partial remains after staging")
            event(
                "barrier_intent",
                dict(
                    root=str(H.EXTERNAL), directories=[str(p) for p in sorted(touched)]
                ),
            )
            result["syncfs_calls"] += 1
            V2.syncfs_barrier(H.EXTERNAL)
            for path in sorted(touched, key=lambda p: (-len(p.parts), str(p))):
                V2.fsync_directory(path)
            event("barrier_complete", dict(syncfs_calls=1, directories=len(touched)))
            progress("post_barrier_readback", files=0)
            for index, row in enumerate(plan["rows"], 1):
                if row["action"] == "reuse_published_C05":
                    info = H.stamp(Path(row["destination"]))
                    H.need(info == row["C05_state_stat"], "published C05 CAS changed")
                    method = "unchanged_published_C05_STATE_stat"
                else:
                    actual, info = H.stable_sha(Path(row["destination"]))
                    H.need(
                        actual == row["sha256"] and info["bytes"] == row["bytes"],
                        "post-barrier destination mismatch",
                    )
                    if row["action"] == "copy_absent":
                        H.need(
                            info["nlink"] == 1, "new staged target is not independent"
                        )
                    else:
                        H.need(
                            info == row["destination_stat"],
                            "pre-existing fresh destination identity changed",
                        )
                    method = "full_post_barrier_readback"
                checked[row["relative"]] = info
                result["verified"].append(
                    dict(
                        relative=row["relative"],
                        sha256=row["sha256"],
                        stat=info,
                        method=method,
                    )
                )
                if index % 1000 == 0:
                    progress("post_barrier_readback", files=index)
            H.need(authority(plan) == initial, "authority changed while staging")
            V2.owned_inputs()
            V2.v1_stop_proof(initial, prewrite=False)
            for row in plan["rows"]:
                H.need(
                    H.stamp(Path(row["source"])) == row["source_stat"]
                    and H.stamp(Path(row["destination"])) == checked[row["relative"]],
                    "source/destination changed after verification",
                )
            for item in result["quarantined"]:
                actual, info = H.stable_sha(Path(item["destination"]))
                H.need(
                    actual == item["sha256"] and info == item["after"],
                    "quarantined evidence changed",
                )
            all_cas = {r["sha256"] for r in plan["rows"] if r["kind"] == "CAS"}
            copied_cas = {
                r["sha256"]
                for r in plan["rows"]
                if r["kind"] == "CAS" and r["action"] == "copy_absent"
            }
            reused_cas = {
                r["sha256"]
                for r in plan["rows"]
                if r["action"] == "reuse_published_C05"
            }
            fresh_existing = {
                r["sha256"]
                for r in plan["rows"]
                if r["kind"] == "CAS" and r["action"] == "verified_existing_fresh"
            }
            fresh_after = copied_cas | fresh_existing
            H.need(
                not (reused_cas & fresh_after) and reused_cas | fresh_after == all_cas,
                "CAS verification partition incomplete",
            )
            result.update(
                status=SUCCESS,
                bytes_copied=sum(r["bytes"] for r in result["staged"]),
                source_CAS_fully_hashed=len(copied_cas),
                source_CAS_covered_by_manifest=len(all_cas),
                source_CAS_stream_hashed=sorted(copied_cas),
                source_CAS_deferred_to_original_mirror=sorted(all_cas - copied_cas),
                destination_CAS_reused_published_C05=sorted(reused_cas),
                destination_CAS_fresh_existing_pre_barrier=sorted(fresh_existing),
                destination_CAS_fully_hashed_after_barrier=sorted(fresh_after),
                destinations_fully_hashed_after_barrier=sum(
                    v["method"] == "full_post_barrier_readback"
                    for v in result["verified"]
                ),
                final_directory_barrier_count=len(touched),
            )
        except BaseException as error:
            result.update(
                status="failed_all_unpublished_evidence_retained", error=repr(error)
            )
            if hasattr(error, "receipt"):
                result["portable_failure_receipt"] = error.receipt
                if error.receipt.get("file_fsync_performed") is True:
                    result["owned_partial_file_fsync_completed"] = True
                result["failed_portable_observation"] = dict(
                    source_unlinked=error.receipt.get("source_unlinked", False),
                    owned_partial_source_exists=os.path.lexists(
                        plan["partials"][0]["source"]
                    ),
                )
                if error.receipt.get("source_unlinked") is True:
                    moved = plan["partials"][0]["source"]
                    if moved not in result["relocated_partial_source_paths"]:
                        result["relocated_partial_source_paths"].append(moved)
            raise
        finally:
            result.update(
                completed_unix_ns=time.time_ns(),
                elapsed_wall_s=time.perf_counter() - wall,
                process_cpu_s=time.process_time() - cpu,
            )
            event("final", result)
            V2.create_json(audit / "RESULT.json", result)
    progress(
        "complete",
        status=result["status"],
        receipt=str(audit / "RESULT.json"),
        copied=len(result["staged"]),
        bytes_copied=result["bytes_copied"],
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--quiescent", action="store_true")
    args = parser.parse_args()
    if not args.execute or not args.quiescent:
        parser.error(
            "requires --execute --quiescent after the verified V2 no-move failure"
        )
    run()
