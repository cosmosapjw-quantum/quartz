#!/usr/bin/env python3
"""Close the explicit SSD recovery after20 publications and the original restore.

This creates two new receipts only. It never opens the failed USB backup,
changes a publication/state file, reruns research/restore, or removes backups.
The SSD checkpoint shares the source device; USB completion remains false.
"""

from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
HOT = ROOT.parent / "quartz_origin156_backup_hot_20261205"
HOTOPS = HOT.with_name(HOT.name + "_operations")
PARENT = ROOT.parent / "quartz_origin155_causal_memory_20261205"
BASE = "33dab1ff1a06b162fdb64c5401159fb22ff58026"
BRANCH = "research/quartz-origin156-amortized-memory-20261205"
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
SCHEMA = "origin156_ssd_operational_closure/v1"
STATUS = "twenty_stages_published_ssd_restore_verified_usb_copy_incomplete"
SOURCE_PINS = {
    "ssd_checkpoint156.py": "a7c7181a8ec7e9bbaa0697a3d5a6ab484e625d24443b5b4df1c7548a8b25e603",
    "common156.py": "0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e",
    "hot_backup156.py": "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac",
    "restore156.py": "afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0",
    "restore_probe156.py": "e40469562a260c0730408e6624f1bcc67ca61147e35e8bcab8f51a3dce77ede8",
}
RECOVERY_PINS = {
    "consolidation156/STOP_V3_FOR_SSD156.json": "6ded1888d7495bc677a3f2dbbe8c2babf2bb6aab211e6d77b21c37162befd86f",
    "consolidation156/STOP_V3_VERIFIED156.json": "3b75746c111b71177812d982512d9cc532c07e6131fa8e3143610790298525e7",
    "consolidation156/IO_HEALTH156.json": "18639b767d0bc970216d64a3c77aef0fa901e7cbb10cad67861fb396b8cc87b9",
    "FINISH_OPERATIONS_V3_156.json": "1c8129f6375697038078b077e880512edb352780a089d15e55d54e9e27d1ad78",
}
QMC_SESSION = "quartz156-v3-59e013b7e2844c65"
QMC_RESULT_SHA = "bda814bb7d0fd624aa964fec158ab558913183824d529cb9dd69b0be22e84d35"
LEGACY_STATE_SHA = "eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2"


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def relative(value):
    p = PurePosixPath(value)
    need(
        isinstance(value, str)
        and value
        and "\\" not in value
        and "\x00" not in value
        and not p.is_absolute()
        and str(p) == value
        and ".." not in p.parts
        and value != ".",
        "invalid relative evidence path",
    )
    return value


def stamp(s):
    return (
        s.st_dev,
        s.st_ino,
        s.st_size,
        s.st_mtime_ns,
        s.st_ctime_ns,
        s.st_mode,
        s.st_nlink,
    )


def identity(path, contents=False):
    p = Path(path)
    need(
        p.is_absolute()
        and p.parent.resolve(strict=True) == p.parent
        and not p.is_symlink(),
        "symlink/nonabsolute evidence path",
    )
    before = p.lstat()
    need(stat.S_ISREG(before.st_mode), "regular evidence required")
    h = hashlib.sha256()
    chunks = []
    with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        need(
            stamp(os.fstat(f.fileno())) == stamp(before), "evidence changed before open"
        )
        for raw in iter(lambda: f.read(1024 * 1024), b""):
            h.update(raw)
            if contents:
                chunks.append(raw)
        need(
            stamp(os.fstat(f.fileno())) == stamp(before), "evidence changed during read"
        )
    need(stamp(p.lstat()) == stamp(before), "evidence path changed")
    return (
        dict(
            path=str(p),
            sha256=h.hexdigest(),
            bytes=before.st_size,
            mode=stat.S_IMODE(before.st_mode),
        ),
        stamp(before),
        b"".join(chunks),
    )


def strict_json(raw):
    def pairs(items):
        d = {}
        for key, value in items:
            need(key not in d, "duplicate JSON field")
            d[key] = value
        return d

    def bad(value):
        raise RuntimeError("nonfinite JSON: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def git(*args, root=ROOT):
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", *args],
        cwd=root,
        text=True,
        timeout=180,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    ).strip()


def create(path, raw):
    need(path.parent.resolve(strict=True) == path.parent, "output parent symlink")
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb"
    ) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    result, _, _ = identity(path)
    need(
        result["sha256"] == hashlib.sha256(raw).hexdigest(), "closure readback differs"
    )
    return result


def validate_restore(readback, manifest, publications, historical, sizes):
    head, tree = manifest["head"], manifest["tree"]
    need(
        readback["status"] == "implementation_verified" and readback["stage"] == "C10",
        "full C10 restore incomplete",
    )
    need(
        readback["head"] == head
        and readback["tree"] == tree
        and readback["publication"] == publications[-1],
        "restore publication/head/tree differs",
    )
    need(
        readback["manifest_sha256"] == publications[-1]["manifest_sha"]
        and readback["backup_directory_used"] == str(HOT),
        "restore must use exact promoted HOT",
    )
    need(
        readback["bundle_sha256"] == publications[-1]["bundle_sha"]
        and readback["mathharness_sha256"] == publications[-1]["mathharness_sha"],
        "restore bundle/harness identity differs",
    )
    n = len(manifest["data"])
    need(
        readback["data_paths_restored"]
        == readback["data_file_modes_and_sizes_verified"]
        == readback["post_probe_all_restored_files_verified"]
        == n,
        "restore path/mode/full post-probe coverage",
    )
    need(
        readback["historical_manifest_identities"] == historical,
        "restore historical20 manifest coverage differs",
    )
    current = set(manifest["data"].values())
    need(
        readback["cas_objects_checked"] == len(sizes)
        and readback["current_unique_cas_objects"] == len(current)
        and readback["historical_only_cas_objects_verified"]
        == len(set(sizes) - current)
        and readback["historical_union_unique_bytes"] == sum(sizes.values()),
        "restore historical CAS union accounting differs",
    )
    need(
        readback["native_restore_probe"]["status"]
        == readback["external_restore_probe"]["status"]
        == "implementation_verified"
        and readback["native_restore_probe"]["returncode"]
        == readback["external_restore_probe"]["exit_code"]
        == 0,
        "actual native/external restored probe failed",
    )
    need(
        readback["code_source_files_modified"] is False
        and readback["original_asset_paths_opened"] is False
        and readback["new_scientific_games"] == readback["new_scientific_fits"] == 0,
        "restore scientific/source scope differs",
    )


def close():
    need(__debug__, "optimized Python is not supported")
    need(
        not os.path.lexists(OPS / "FINAL_CLOSURE156.json")
        and not os.path.lexists(HOT / "FINAL_CLOSURE156.json"),
        "preserve prior closure attempt",
    )
    observed, evidence = {}, {}

    def read(path, expected=None, lines=False):
        ident, before, raw = identity(path, True)
        need(
            expected is None or ident["sha256"] == expected,
            "source/evidence SHA differs: " + str(path),
        )
        observed[str(path)] = before
        evidence[str(path)] = ident
        return [strict_json(x) for x in raw.splitlines()] if lines else strict_json(
            raw
        ), ident

    recovery = {}
    for name, expected in RECOVERY_PINS.items():
        value, ident = read(OPS / name, expected)
        recovery[Path(name).name] = dict(
            ident,
            observed_schema=value.get("schema"),
            observed_status=value.get("status"),
            observed_phase=value.get("phase"),
        )
    stop, _ = read(
        OPS / "consolidation156/STOP_V3_VERIFIED156.json",
        RECOVERY_PINS["consolidation156/STOP_V3_VERIFIED156.json"],
    )
    need(
        stop.get("schema") == "origin156_usb_copy_stop_observation/v1"
        and stop.get("status")
        == "preseed_and_parent_drivers_terminated_failure_preserved",
        "controlled USB copy stop incomplete",
    )
    failed, _ = read(
        OPS / "FINISH_OPERATIONS_V3_156.json",
        RECOVERY_PINS["FINISH_OPERATIONS_V3_156.json"],
    )
    need(
        failed.get("phase") == "failed_preserve_all_evidence"
        and failed.get("completed") is False,
        "old USB failure evidence missing",
    )
    qmc, qmc_id = read(
        OPS / "qmc_guard156" / QMC_SESSION / "RESULT.json", QMC_RESULT_SHA
    )
    qplan, qplan_id = read(
        OPS / "qmc_guard156" / QMC_SESSION / "PLAN.json", qmc["plan_sha256"]
    )
    need(
        qmc.get("schema") == "origin156_exact_QMC_pause_result/v1"
        and qmc.get("session") == qplan.get("session") == QMC_SESSION
        and qmc.get("status") == "released"
        and qmc.get("failure") is None
        and len(qmc.get("resumed", [])) == 7
        and all(
            r["status"] == "SIGCONT_sent_running_state_observed" for r in qmc["resumed"]
        ),
        "exact seven QMC resume observations incomplete",
    )
    completed, completion_id = read(
        OPS / "ssd_recovery156/SSD_PUBLICATION_COMPLETE156.json"
    )
    need(
        completed.get("schema") == "origin156_ssd_publication_complete/v1"
        and completed.get("status")
        == "twenty_stages_published_ssd_full_restore_pending"
        and completed.get("backend") == str(HOT)
        and completed.get("usb_copy_complete") is False
        and completed.get("same_device_failure_domain") is True
        and completed.get("original_hot_state_unchanged") is True,
        "SSD publication protocol incomplete or dishonest media claim",
    )
    policy, policy_id = read(
        D / "SSD_STORAGE_POLICY156.json", completed["policy_sha256"]
    )
    legacy, legacy_id = read(HOTOPS / "STATE156.json", LEGACY_STATE_SHA)
    need(
        completed.get("original_hot_state_sha256")
        == policy.get("original_hot_state_sha256")
        == LEGACY_STATE_SHA
        and legacy.get("last_external_stage") == "C05",
        "immutable legacy C05 STATE differs",
    )
    need(
        policy.get("schema") == "origin156_ssd_storage_policy/v1"
        and policy.get("protocol")
        == completed.get("protocol")
        == "origin156_explicit_same_device_ssd_checkpoint/v1"
        and policy.get("backend") == str(HOT)
        and policy.get("usb_copy_complete") is False
        and policy.get("independent_physical_device") is False
        and policy.get("same_device_failure_domain") is True
        and policy.get("final_full_restore_required") is True
        and policy.get("final_restore_source_sha256") == SOURCE_PINS["restore156.py"]
        and policy.get("source_pins") == completed["source_pins"],
        "exact SSD storage policy differs",
    )
    source_ids = {}
    for name, expected in {**completed["source_pins"], **SOURCE_PINS}.items():
        need(
            name not in SOURCE_PINS
            or completed["source_pins"].get(name, expected) == expected,
            "publication changed frozen source pin",
        )
        source = D / relative(name)
        ident, before, _ = identity(source)
        need(ident["sha256"] == expected, "frozen/publisher source changed: " + name)
        source_ids[name] = ident
        observed[str(source)] = before
    need(
        "ssd_checkpoint156.py" in completed["source_pins"],
        "SSD publisher own source pin absent",
    )
    self_id, self_before, _ = identity(Path(__file__).resolve())
    source_ids["close_ssd_operations156.py"] = self_id
    observed[self_id["path"]] = self_before
    publications, publication_id = read(HOT / "PUBLICATION156.jsonl", lines=True)
    need([p["stage"] for p in publications] == ORDER, "all20 SSD publications required")
    latest = publications[-1]
    head, tree = latest["head"], latest["tree"]
    need(
        latest["remote"] == completed["head"] == head and completed["tree"] == tree,
        "SSD completion/latest publication differs",
    )
    need(
        completed.get("publication") == latest
        and completed.get("publication_stages")
        == completed.get("drift_watchdog_stages")
        == 20
        and completed.get("stage_order") == ORDER
        and completed.get("full_restore_completed") is False,
        "publication-only completion scope differs",
    )
    stage_evidence = {}
    recorded = {r["stage"]: r for r in completed["remaining_stage_receipts"]}
    need(
        set(recorded) == {"C07", "C08", "C09", "C10"},
        "four SSD stage dispatches required",
    )
    by_stage = {r["stage"]: r for r in publications}
    for label in ("C06", "C07", "C08", "C09", "C10"):
        state, sid = read(OPS / "ssd_recovery156" / ("STATE-" + label + ".json"))
        expected_status = (
            "existing_C06_promoted_after_durable_full_CAS_verification"
            if label == "C06"
            else "ssd_stage_published_durable_and_full_CAS_verified"
        )
        need(
            state.get("schema") == "origin156_ssd_checkpoint_state/v1"
            and state.get("status") == expected_status
            and state["stage"] == label
            and state["publication"] == by_stage[label]
            and state["backend"] == str(HOT)
            and state["source_pins"] == completed["source_pins"]
            and state["policy_sha256"] == policy_id["sha256"]
            and state["original_hot_state_sha256"] == LEGACY_STATE_SHA
            and state["original_hot_state_unchanged"] is True
            and state["usb_copy_complete"] is False
            and state["full_restore_completed"] is False,
            "SSD stage state contract differs",
        )
        need(
            state.get("barrier", {}).get("syncfs_calls") == 1
            and state.get("barrier", {}).get("directory_fsync") is True,
            "SSD stage durability barrier missing",
        )
        stage_evidence[label] = {"state": sid}
        if label != "C06":
            dispatch, did = read(OPS / "ssd_recovery156" / (label + "_DISPATCH.json"))
            need(
                dispatch == recorded[label]
                and dispatch["publication"] == by_stage[label]
                and dispatch["state"]["sha256"] == sid["sha256"]
                and dispatch["state"]["bytes"] == sid["bytes"],
                "SSD dispatch/state differs",
            )
            log = OPS / "ssd_recovery156" / (label + ".log")
            lid, before, _ = identity(log)
            need(
                dispatch["log"]["path"] == str(log)
                and dispatch["log"]["sha256"] == lid["sha256"]
                and dispatch["log"]["bytes"] == lid["bytes"],
                "SSD stage log identity differs",
            )
            observed[str(log)] = before
            stage_evidence[label].update(dispatch=did, log=lid)
    need(
        git("branch", "--show-current") == BRANCH
        and git("rev-parse", "HEAD") == head
        and git("rev-parse", "HEAD^{tree}") == tree
        and git("status", "--porcelain") == "",
        "exact clean C10 worktree required",
    )
    need(
        git("ls-remote", "origin", "refs/heads/" + BRANCH).split()
        == [head, "refs/heads/" + BRANCH],
        "exact remote C10 missing",
    )
    need(
        git("rev-parse", "HEAD", root=PARENT) == BASE
        and git("status", "--porcelain", root=PARENT) == "",
        "original155 parent changed",
    )
    stages, _ = read(D / "STAGES156.jsonl", lines=True)
    drift, _ = read(D / "DRIFT156.jsonl", lines=True)
    need(
        [r["stage"] for r in stages] == [r["stage"] for r in drift] == ORDER,
        "all20 stage/drift records required",
    )
    need(
        all(r["parent_unchanged"] and r["protected_assets"] for r in drift),
        "drift protection failed",
    )
    science, science_id = read(D / "FINAL_RESEARCH156.json")
    harness, harness_id = read(D / "MATHHARNESS156.json")
    update, update_id = read(D / "HARNESS_UPDATE156.json")
    names = ["N156-" + s for s in ORDER]
    need(
        set(harness["candidates"]) == set(names) and science["actual_candidates"] == 20,
        "twenty candidates required",
    )
    events = [
        (key, event)
        for key, row in harness["candidates"].items()
        for event in row["empirical_events"]
    ]
    need(
        len(events) == science["actual_empirical_events"] == len(update["events"]) == 9
        and len(set(events)) == len({x["event_id"] for x in update["events"]}) == 9
        and update["blocked_events"] == []
        and set(events) == {(x["candidate"], x["event_id"]) for x in update["events"]},
        "nine empirical events differ",
    )
    weights = {key: harness["candidates"][key]["proposal_weight"] for key in names}
    need(
        weights == science["final_weights"]
        and all(math.isfinite(x) and x >= 0 for x in weights.values())
        and abs(sum(weights.values()) - 1) < 1e-12,
        "final20 weights differ",
    )
    need(
        harness_id["sha256"]
        == science["mathharness_sha256"]
        == latest["mathharness_sha"],
        "final harness source mismatch",
    )
    for name, expected in (
        ("RESULTS156.json", science["results_sha256"]),
        ("MUTATION_CLOSE156.json", science["mutation_sha256"]),
    ):
        ident, before, _ = identity(D / name)
        need(ident["sha256"] == expected, "final scientific identity differs")
        observed[str(D / name)] = before
        evidence[str(D / name)] = ident
    historical, sizes, manifest, manifest_id = [], {}, None, None
    for p in publications:
        name = relative(p["manifest"])
        need("/" not in name, "top-level manifest required")
        m, ident = read(HOT / name, p["manifest_sha"])
        need(
            m["stage"] == p["stage"]
            and m["head"] == p["head"]
            and set(m["data"]) == set(m["data_meta"]),
            "manifest metadata differs",
        )
        for rel, sha in m["data"].items():
            relative(rel)
            n = m["data_meta"][rel]["bytes"]
            need(sha not in sizes or sizes[sha] == n, "inconsistent CAS size")
            sizes[sha] = n
        need(
            p["cas_unique_objects_verified"] == len(sizes),
            "publication CAS union count differs",
        )
        historical.append(
            dict(
                stage=m["stage"],
                manifest=name,
                manifest_sha256=p["manifest_sha"],
                data_paths=len(m["data"]),
                unique_cas_references=len(set(m["data"].values())),
            )
        )
        manifest, manifest_id = m, ident
    for name in ("common156.py", "restore156.py"):
        record = manifest["restore_tools"][name]
        need(
            record["sha256"] == SOURCE_PINS[name],
            "final saved restore source pin differs",
        )
        saved = HOT / relative(record["path"])
        ident, before, _ = identity(saved)
        need(
            ident["sha256"] == record["sha256"] and ident["bytes"] == record["bytes"],
            "saved restore source bytes differ",
        )
        observed[str(saved)] = before
        evidence[str(saved)] = ident
    readback, readback_id = read(HOT / "READBACK-C10.json")
    validate_restore(readback, manifest, publications, historical, sizes)
    ci, ci_id = read(OPS / "CI_FINAL_OBSERVATION156.json")
    need(
        ci["commit"] == head
        and ci.get("all_observed_jobs_completed") is True
        and type(ci["all_ci_green"]) is bool,
        "exact completed final CI required",
    )
    for path, before in observed.items():
        need(
            stamp(Path(path).lstat()) == before, "closure input changed before receipt"
        )
    need(
        git("rev-parse", "HEAD") == head and git("status", "--porcelain") == "",
        "C10 worktree changed before receipt",
    )
    value = dict(
        schema=SCHEMA,
        status=STATUS,
        observed_unix_ns=time.time_ns(),
        user_date="2026-12-05",
        user_timezone="Asia/Seoul",
        branch=BRANCH,
        head=head,
        tree=tree,
        parent=BASE,
        git_remote_head_verified=True,
        git_worktree_clean=True,
        parent_worktree_unchanged=True,
        publication=publication_id,
        publication_stages=20,
        stage_order=ORDER,
        drift_watchdog_stages=20,
        actual_candidates=20,
        actual_empirical_events=9,
        scientific_closure=science_id,
        science=science["declaration"],
        claims=science["claims"],
        final_weights=weights,
        harness_update=update_id,
        manifest=manifest_id,
        readback=readback_id,
        restored=dict(
            cas_objects=readback["cas_objects_checked"],
            historical_only_objects=readback["historical_only_cas_objects_verified"],
            paths=readback["data_paths_restored"],
            historical_union_unique_bytes=readback["historical_union_unique_bytes"],
            elapsed_s=readback["elapsed_s"],
            native_status=readback["native_restore_probe"]["status"],
            external_status=readback["external_restore_probe"]["status"],
            file_modes_and_sizes_verified=readback[
                "data_file_modes_and_sizes_verified"
            ],
            post_probe_paths_verified=readback[
                "post_probe_all_restored_files_verified"
            ],
            environment_scope=readback["environment_scope"],
        ),
        backup_media=dict(
            checkpoint_path=str(HOT),
            independent_physical_device=False,
            usb_completion=False,
        ),
        ssd_publication=completion_id,
        ssd_stage_evidence=stage_evidence,
        immutable_legacy_STATE=legacy_id,
        storage_policy=dict(identity=policy_id, declaration=policy),
        source_pins=source_ids,
        recovery_evidence=recovery,
        pinned_full_restore_verified=True,
        full_CAS_payloads_rehashed_by_closure=False,
        QMC_release=dict(
            result=qmc_id,
            plan=qplan_id,
            status="released",
            exact_processes_resumed=7,
            CPU_progress_claimed=False,
            scope="SIGCONT and non-stopped state observations; six D and one R are not proof of computational progress.",
        ),
        scientific_source_storage_wording_amendment="Original FINAL_RESEARCH source remains unchanged; its external-media/duplicate-cleanup prerequisites are replaced by this explicit SSD protocol and later curated global cleanup.",
        duplicate_cleanup=dict(
            status="deferred_to_verified_curated_consolidation", removed_paths=[]
        ),
        ci=dict(identity=ci_id, all_ci_green=ci["all_ci_green"], summary=ci["summary"]),
        no_new_scientific_trials=True,
        closure_is_postcommit_evidence=True,
        cloud_backup_claim=False,
        failed_USB_backup_opened=False,
        evidence=evidence,
    )
    raw = (
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode()
    # The authoritative OPS receipt appears only after its HOT twin is durable.
    hot_id = create(HOT / "FINAL_CLOSURE156.json", raw)
    local_id = create(OPS / "FINAL_CLOSURE156.json", raw)
    need(hot_id["sha256"] == local_id["sha256"], "closure twin mismatch")
    return dict(
        status=STATUS,
        local=local_id,
        checkpoint=hot_id,
        head=head,
        all_ci_green=ci["all_ci_green"],
    )


if __name__ == "__main__":
    need(
        len(sys.argv) == 1, "this recovery closure has no permissive override arguments"
    )
    print(json.dumps(close(), sort_keys=True), flush=True)
