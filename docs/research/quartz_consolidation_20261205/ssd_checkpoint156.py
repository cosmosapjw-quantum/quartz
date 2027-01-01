#!/usr/bin/env python3
"""Explicit SSD checkpoint continuation after a preserved USB/UAS failure.

Frozen research/stage/common/H source bytes remain unchanged.  This process
installs one declared in-memory H.checkpoint adapter and never calls the old
H.load_state(), H.mirror(), or external cleanup.  Full C10 restore is separate.
"""

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import argparse
import ctypes
import hashlib
import importlib
import importlib.util
import json
import os
import re
import stat
import sys
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
RUN = ROOT.parent / "quartz_origin156_amortized_memory_run_20261205"
HOT = ROOT.parent / "quartz_origin156_backup_hot_20261205"
LEGACY_OPS = HOT.with_name(HOT.name + "_operations")
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
EPOCH = OPS / "ssd_recovery156"
RAW = RUN / "verification156/storage_ssd_recovery"
POLICY = D / "SSD_STORAGE_POLICY156.json"
ORDER = tuple(f"{p}{i:02}" for p in ("R", "C") for i in range(1, 11))
STOPPED = (1881767, 1881776, 1881777)
PROTOCOL = "origin156_explicit_same_device_ssd_checkpoint/v1"
C06 = dict(
    head="3efec7673ddd1237363584f4b7b2a3d3f72d61bd",
    tree="d2b26e6b83a63fa65179042ff8e1c769a5d4472c",
    manifest_sha="c2bf7591c85f96f86845d16548589c77b4b43c59ee1b153b0563d568f7a233cc",
)
PINS = {
    "hot_backup156.py": "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac",
    "common156.py": "0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e",
    "stage156.py": "c599dbad10cd67c6e0aa84ba394f94521e664c7391299fb598998deb9befaa4b",
    "publish_remaining156.py": "1386b67f22fa9f4431a6d28fbbe630f01a58011587e7816a62c2419142b06226",
    "finalize_research156.py": "fc4acb296718cebcfc03c284937589ca75b1092aa4c9831e17d03b17734eb920",
    "restore156.py": "afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0",
    "mutation156.py": "e5724b0c8cba02204b215029e015807a4cff3aa3e70723929a476144b3c858e1",
    "RESULTS156.json": "e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86",
}
EVIDENCE_PINS = {
    "consolidation156/STOP_V3_FOR_SSD156.json": "6ded1888d7495bc677a3f2dbbe8c2babf2bb6aab211e6d77b21c37162befd86f",
    "consolidation156/STOP_V3_VERIFIED156.json": "3b75746c111b71177812d982512d9cc532c07e6131fa8e3143610790298525e7",
    "consolidation156/IO_HEALTH156.json": "18639b767d0bc970216d64a3c77aef0fa901e7cbb10cad67861fb396b8cc87b9",
    "consolidation156/IO_HEALTH156.txt": "d8468b361a1e16a65163c13d8a9330b77339e4196f1ec1b543beac089305604d",
    "FINISH_OPERATIONS_V3_156.json": "1c8129f6375697038078b077e880512edb352780a089d15e55d54e9e27d1ad78",
}
V3_SOURCE_SHA = "909b056e585d9c525a72df34a9799f1bef773093247a513dfaf74fc111adab0a"
INHERITED_PLAN_SHA = "26edba2f0afde3bc0529203ecbf114d7e340c17278d3669556f1ac11d2c63938"
V3_DISPATCH_SHA = "6896372e1a4b30c6cd21ce7e4b53486c77bda17860cf963f4bc910ff113c9693"
V3_AUDIT = "C06-1796457740220469591"
V3_PLAN_SHA = "ee3801a078ceca73bb051924f8c61d56cc9bb83280d29900a4f616ce728a8fd8"
LEGACY_STATE_SHA = "eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2"


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def stamp(s):
    return (
        s.st_dev,
        s.st_ino,
        s.st_size,
        s.st_mode,
        s.st_mtime_ns,
        s.st_ctime_ns,
        s.st_nlink,
    )


def regular_bytes(path):
    path = Path(path)
    need(
        path.is_absolute() and path.parent.resolve(strict=True) == path.parent,
        "noncanonical evidence/source parent",
    )
    before = path.lstat()
    need(stat.S_ISREG(before.st_mode), "regular evidence/source required: " + str(path))
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        need(stamp(os.fstat(f.fileno())) == stamp(before), "source changed before open")
        payload = f.read()
        need(stamp(os.fstat(f.fileno())) == stamp(before), "source changed during read")
    need(stamp(path.lstat()) == stamp(before), "source path changed during read")
    return payload, dict(
        path=str(path), sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload)
    )


def identity(path, expected=None):
    payload, info = regular_bytes(path)
    need(
        expected is None or info["sha256"] == expected,
        "source/evidence SHA mismatch: " + str(path),
    )
    return info


def read_json(path, expected=None):
    payload, info = regular_bytes(path)
    need(
        expected is None or info["sha256"] == expected,
        "JSON SHA mismatch: " + str(path),
    )
    return json.loads(payload), info


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need(
        path.parent.resolve(strict=True) == path.parent, "output parent symlink refused"
    )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)
    result = identity(path)
    need(
        result["sha256"] == hashlib.sha256(payload).hexdigest(),
        "output byte readback differs",
    )
    return result


def save(path, value):
    return save_bytes(
        path,
        (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    )


def copy_private(path, destination, expected=None):
    payload, info = regular_bytes(path)
    need(
        expected is None or info["sha256"] == expected,
        "private source identity differs",
    )
    copied = save_bytes(destination, payload)
    need(
        identity(path) == info and copied["sha256"] == info["sha256"],
        "private evidence copy changed",
    )
    return dict(source=info, copy=copied)


def source_pins():
    result = {
        name: identity(D / name, digest)["sha256"] for name, digest in PINS.items()
    }
    result["ssd_checkpoint156.py"] = identity(D / "ssd_checkpoint156.py")["sha256"]
    need(
        result["ssd_checkpoint156.py"] == identity(Path(__file__).resolve())["sha256"],
        "executing driver differs from staged D source",
    )
    return result


def check_stop(stop, observed, finish):
    need(
        stop.get("schema") == "origin156_controlled_usb_copy_stop/v1"
        and stop.get("status") == "exact_child_identity_verified_before_SIGTERM"
        and stop.get("pid") == 1881777
        and stop.get("signal") == "SIGTERM"
        and stop.get("other_processes_signalled") is False
        and stop.get("scientific_trials_modified") is False,
        "wrong controlled V3 stop proof",
    )
    need(
        observed.get("schema") == "origin156_usb_copy_stop_observation/v1"
        and observed.get("status")
        == "preseed_and_parent_drivers_terminated_failure_preserved"
        and observed.get("processes_present") == {str(p): False for p in STOPPED},
        "wrong stopped-writer proof",
    )
    need(
        observed.get("finish") == finish
        and observed.get("finish_sha256")
        == EVIDENCE_PINS["FINISH_OPERATIONS_V3_156.json"],
        "stop/finish identity mismatch",
    )
    need(
        finish.get("phase") == "failed_preserve_all_evidence"
        and finish.get("completed") is False
        and finish.get("automatic_retry") is False
        and finish.get("last_returncode") == 241,
        "failed USB attempt must remain failed",
    )


def writers():
    names = {
        "hot_backup156.py",
        "common156.py",
        "stage156.py",
        "publish_remaining156.py",
        "finish_operations156.py",
        "finish_operations_v3_156.py",
        "ssd_checkpoint156.py",
        "resume_C06_mirror156.py",
        "resume_C06_mirror_v2_156.py",
        "resume_C06_mirror_v3_156.py",
        "bulk_preseed_c06_156.py",
        "bulk_preseed_c06_v2_156.py",
        "bulk_preseed_c06_v3_156.py",
        "run_bulk_preseed_v3_156.py",
        "run_bulk_preseed_v2_156.py",
    }
    found = []
    for row in Path("/proc").iterdir():
        if not row.name.isdecimal() or int(row.name) == os.getpid():
            continue
        try:
            args = (row / "cmdline").read_bytes().split(b"\0")
            bound = []
            for raw in args:
                arg = raw.decode(errors="replace")
                if (
                    arg.startswith(str(ROOT) + "/") or arg.startswith(str(OPS) + "/")
                ) and Path(arg).name in names:
                    bound.append(arg)
            if bound:
                found.append(
                    dict(
                        pid=int(row.name),
                        name=(row / "comm").read_text().strip(),
                        scripts=bound,
                    )
                )
        except (FileNotFoundError, ProcessLookupError):
            pass
        except PermissionError:
            # Do not infer quiescence if an owned process cannot be inspected.
            status = (row / "status").read_text()
            uid = next(
                (
                    line.split()[1]
                    for line in status.splitlines()
                    if line.startswith("Uid:")
                ),
                None,
            )
            need(
                uid is not None and int(uid) != os.getuid(),
                "owned process argv unreadable: " + row.name,
            )
    return found


def quiescent():
    need(
        not any(Path("/proc", str(pid)).exists() for pid in STOPPED),
        "stopped writer PID exists again",
    )
    observed = writers()
    need(
        not observed,
        "another Quartz storage/stage writer is live: " + json.dumps(observed),
    )
    return observed


def sequence(published, admitted):
    for name in ("STAGES156.jsonl", "DRIFT156.jsonl"):
        values = [
            json.loads(line)
            for line in regular_bytes(D / name)[0].decode().splitlines()
            if line
        ]
        need(
            [v["stage"] for v in values] == list(ORDER[:published]),
            name + " is not the exact stage prefix",
        )
    h, _ = read_json(D / "MATHHARNESS156.json")
    expected = ["N156-" + x for x in ORDER[:admitted]]
    need(
        [v["candidate"] for v in h["stage_history"]] == expected
        and set(h["candidates"]) == set(expected),
        "candidate admission prefix differs",
    )


def sync_hot():
    """One checked filesystem durability barrier; no USB path is opened."""
    fd = os.open(HOT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        library = ctypes.CDLL(None, use_errno=True)
        operation = library.syncfs
        operation.argtypes = [ctypes.c_int]
        operation.restype = ctypes.c_int
        if operation(fd) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        os.fsync(fd)
    finally:
        os.close(fd)
    sync_dir(HOT.parent)
    return dict(
        syncfs_calls=1, directory_fsync=True, checkpoint_device=HOT.stat().st_dev
    )


def legacy_unchanged(expected):
    need(
        identity(LEGACY_OPS / "STATE156.json")["sha256"] == expected,
        "legacy HOT STATE changed",
    )


def dependencies():
    pins = source_pins()
    sys.path.insert(0, str(D))
    modules = {
        name: importlib.import_module(name)
        for name in (
            "common156",
            "hot_backup156",
            "stage156",
            "publish_remaining156",
            "finalize_research156",
        )
    }
    for name, module in modules.items():
        need(
            Path(module.__file__).resolve() == D / (name + ".py"),
            "wrong imported frozen module: " + name,
        )
    H = modules["hot_backup156"]
    need(
        (H.ROOT, H.D, H.RUN, H.HOT, H.OPS) == (ROOT, D, RUN, HOT, LEGACY_OPS),
        "frozen H runtime paths differ",
    )
    spec = importlib.util.spec_from_file_location(
        "_ssd156_unchanged_common", D / "common156.py"
    )
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    need(
        (common.ROOT, common.D, common.RUN, common.BASE, common.BR)
        == (ROOT, D, RUN, H.BASE, H.BRANCH),
        "frozen common identity differs",
    )
    common.BACKUP = HOT
    need(source_pins() == pins, "source changed during import")
    return H, common, modules, pins


def collect_inputs(H):
    pinned = {
        name: read_json(OPS / name, digest)[0]
        for name, digest in EVIDENCE_PINS.items()
        if name.endswith(".json")
    }
    for name, digest in EVIDENCE_PINS.items():
        identity(OPS / name, digest)
    check_stop(
        pinned["consolidation156/STOP_V3_FOR_SSD156.json"],
        pinned["consolidation156/STOP_V3_VERIFIED156.json"],
        pinned["FINISH_OPERATIONS_V3_156.json"],
    )
    old, old_id = read_json(LEGACY_OPS / "STATE156.json", LEGACY_STATE_SHA)
    need(
        old["schema"] == H.SOURCE_SCHEMA
        and old["base"] == H.BASE
        and old["adapter_sha256"] == PINS["hot_backup156.py"]
        and old["expected_common_sha256"] == PINS["common156.py"]
        and old["hot_path"] == str(HOT)
        and old["external_path"] == str(H.EXTERNAL)
        and old["last_external_stage"] == "C05",
        "legacy C05 STATE identity differs",
    )
    previous = old["external_publication_text"]
    need(
        hashlib.sha256(previous.encode()).hexdigest()
        == old["external_publication_sha"],
        "legacy publication SHA differs",
    )
    need(
        [json.loads(x)["stage"] for x in previous.splitlines()] == list(ORDER[:15]),
        "legacy publication prefix differs",
    )
    dispatch, dispatch_id = read_json(
        OPS / "BULK_C06_PRESEED_V3_DISPATCH156.json", V3_DISPATCH_SHA
    )
    need(
        dispatch.get("exit_code") == -15
        and dispatch.get("helper_sha256") == V3_SOURCE_SHA
        and dispatch.get("candidate_admitted") is False
        and dispatch.get("mirror_or_checkpoint_invoked") is False,
        "V3 dispatch does not preserve the stopped failed attempt",
    )
    identity(OPS / "BULK_C06_PRESEED_V3_156.log", dispatch["log_sha256"])
    audit_base = OPS / "bulk_preseed156_v3"
    audits = list(audit_base.iterdir())
    need(
        len(audits) == 1
        and audits[0].is_dir()
        and not audits[0].is_symlink()
        and audits[0].name == V3_AUDIT,
        "exactly one original V3 audit required",
    )
    audit = audits[0]
    plan, plan_id = read_json(audit / "PLAN.json", V3_PLAN_SHA)
    need(
        plan["schema"] == "origin156_portable_saved_plan_resume/v1"
        and plan["context"]["state_sha256"] == old_id["sha256"]
        and plan["inherited_plan"]["sha256"] == INHERITED_PLAN_SHA,
        "V3 plan/legacy state binding differs",
    )
    inherited = Path(plan["inherited_plan"]["path"])
    need(
        inherited.is_relative_to(OPS / "bulk_preseed156_v2")
        and inherited.name == "PLAN.json",
        "unscoped inherited plan path",
    )
    identity(inherited, INHERITED_PLAN_SHA)
    files = [
        (OPS / name, Path("private") / name, digest)
        for name, digest in EVIDENCE_PINS.items()
    ]
    files += [
        (
            LEGACY_OPS / "STATE156.json",
            Path("private/LEGACY_STATE156.json"),
            old_id["sha256"],
        ),
        (
            OPS / "BULK_C06_PRESEED_V3_DISPATCH156.json",
            Path("private/BULK_C06_PRESEED_V3_DISPATCH156.json"),
            dispatch_id["sha256"],
        ),
        (
            OPS / "BULK_C06_PRESEED_V3_156.log",
            Path("private/BULK_C06_PRESEED_V3_156.log"),
            dispatch["log_sha256"],
        ),
        (audit / "PLAN.json", Path("private/V3_PLAN.json"), plan_id["sha256"]),
        (audit / "JOURNAL.jsonl", Path("private/V3_JOURNAL.jsonl"), None),
        (inherited, Path("private/V2_INHERITED_PLAN.json"), INHERITED_PLAN_SHA),
    ]
    result_path = audit / "RESULT.json"
    if result_path.exists():
        files.append((result_path, Path("private/V3_RESULT.json"), None))
    return (
        old_id,
        previous,
        files,
        dict(
            v3_result_present=result_path.exists(), result_absence_is_not_success=True
        ),
    )


class SSDCheckpoint:
    def __init__(self, H, common, pins, policy_sha, old_sha, initial):
        self.H, self.common, self.pins = H, common, pins
        self.policy_sha, self.old_sha, self.latest = policy_sha, old_sha, initial

    def __call__(self, stage, note, extra=()):
        index = ORDER.index(stage)
        need(
            stage in ORDER[16:] and self.latest["stage"] == ORDER[index - 1],
            "SSD checkpoint stage order or duplicate differs",
        )
        sequence(index, index + 1)  # stage156 has admitted exactly this candidate.
        need(
            source_pins() == self.pins, "frozen/driver source changed before checkpoint"
        )
        legacy_unchanged(self.old_sha)
        quiescent()
        before = self.H.package(HOT)
        need(before["latest"] == self.latest, "HOT predecessor differs")
        self.H.verify_remote(self.latest)
        need(self.common.BACKUP == HOT, "frozen common BACKUP redirected unexpectedly")
        seeded = self.H.preseed_run()
        result = self.common.checkpoint(stage, note, extra=tuple(extra))
        barrier = sync_hot()
        after = self.H.package(HOT, full_cas=True)
        need(
            after["latest"] == result,
            "checkpoint result differs from actual HOT publication",
        )
        self.H.verify_remote(result)
        sequence(index + 1, index + 1)
        need(source_pins() == self.pins, "source changed during checkpoint")
        legacy_unchanged(self.old_sha)
        value = dict(
            schema="origin156_ssd_checkpoint_state/v1",
            protocol=PROTOCOL,
            status="ssd_stage_published_durable_and_full_CAS_verified",
            stage=stage,
            head=result["head"],
            tree=result["tree"],
            publication=result,
            publication_sha256=after["publication_sha"],
            backend=str(HOT),
            source_pins=self.pins,
            policy_sha256=self.policy_sha,
            preseed=seeded,
            barrier=barrier,
            historical_union_unique_objects=len(after["sizes"]),
            historical_union_unique_bytes=sum(after["sizes"].values()),
            original_hot_state_sha256=self.old_sha,
            original_hot_state_unchanged=True,
            usb_copy_complete=False,
            independent_physical_device=False,
            same_device_failure_domain=True,
            full_restore_completed=False,
            finished_unix_ns=time.time_ns(),
        )
        save(EPOCH / ("STATE-" + stage + ".json"), value)
        self.latest = result
        return result


def run_stages(stage_module, publisher, finalizer, adapter):
    need(
        [row[0] for row in publisher.STAGES] == list(ORDER[16:]),
        "original remaining definitions differ",
    )
    previous = "C06"
    records = []
    for label, title, definition, lineage in publisher.STAGES:
        # The preceding receipt is immutable and enters the next checkpoint.
        copy_private(
            EPOCH / ("STATE-" + previous + ".json"),
            RAW / "stages" / ("STATE-" + previous + ".json"),
        )
        previous_log = EPOCH / (previous + ".log")
        if previous_log.exists():
            copy_private(previous_log, RAW / "stages" / previous_log.name)
        log = EPOCH / (label + ".log")
        callback = finalizer.close if label == "C10" else None
        started = time.monotonic()
        print(json.dumps(dict(phase="ssd_stage_started", stage=label)), flush=True)
        with log.open("x") as stream, redirect_stdout(stream), redirect_stderr(stream):
            result = stage_module.stage(
                label,
                title,
                definition,
                lineage,
                status="numerically_checked_reserve",
                before_checkpoint=callback,
            )
            stream.flush()
            os.fsync(stream.fileno())
        record = dict(
            stage=label,
            publication=result,
            elapsed_wall_s=time.monotonic() - started,
            log=identity(log),
            state=identity(EPOCH / ("STATE-" + label + ".json")),
            automatic_retry=False,
        )
        save(EPOCH / (label + "_DISPATCH.json"), record)
        records.append(record)
        previous = label
    return records


def execute():
    need(__debug__ and sys.dont_write_bytecode, "run with assertions and python -B")
    need(
        Path(__file__).resolve() == D / "ssd_checkpoint156.py",
        "run the exact staged D driver",
    )
    need(
        not EPOCH.exists() and not RAW.exists() and not POLICY.exists(),
        "SSD attempt/policy already exists; no automatic retry",
    )
    H, common, modules, pins = dependencies()
    old_id, previous, inputs, audit = collect_inputs(H)
    sequence(16, 16)
    identity(
        D / "MATHHARNESS156.json",
        "bd72613820bf1f059428941c7227fbc8c0f0a612555776c9090f3cef1e56ea34",
    )
    need(
        not HOT.is_symlink()
        and HOT.resolve(strict=True) == HOT
        and HOT.stat().st_dev == ROOT.stat().st_dev == RUN.stat().st_dev,
        "expected same-device real HOT path differs",
    )
    quiescent()
    initial = H.package(HOT)
    need(
        initial["latest"]["stage"] == "C06"
        and len(initial["rows"]) == 16
        and all(initial["latest"][key] == expected for key, expected in C06.items()),
        "exact C06 HOT identity differs",
    )
    H.publication_extension(previous, initial["publication_text"], "C06")
    H.verify_remote(initial["latest"])
    EPOCH.mkdir()
    sync_dir(EPOCH.parent)
    RAW.mkdir(parents=True)
    sync_dir(RAW.parent)
    started = dict(
        schema="origin156_ssd_checkpoint_invocation/v1",
        status="started",
        protocol=PROTOCOL,
        pid=os.getpid(),
        started_unix_ns=time.time_ns(),
        source_pins=pins,
        initial_C06=C06,
        backend=str(HOT),
        usb_copy_complete=False,
        original_hot_state=old_id,
        candidate_C06_readmitted=False,
        checkpoint_C06_repeated=False,
    )
    save(EPOCH / "STARTED156.json", started)
    try:
        evidence = [
            copy_private(source, RAW / relative, expected)
            for source, relative, expected in inputs
        ]
        evidence.append(
            copy_private(
                D / "ssd_checkpoint156.py",
                RAW / "source/ssd_checkpoint156.py",
                pins["ssd_checkpoint156.py"],
            )
        )
        private_index = save(
            RAW / "PRIVATE_EVIDENCE156.json",
            dict(
                schema="origin156_private_ssd_recovery_evidence/v1",
                files=evidence,
                audit_boundary=audit,
                external_device_accesses=0,
            ),
        )
        policy = dict(
            schema="origin156_ssd_storage_policy/v1",
            protocol=PROTOCOL,
            status="explicit_storage_policy_change_after_preserved_usb_failure",
            backend=str(HOT),
            prior_usb_stage_verified="C05",
            usb_copy_complete=False,
            independent_physical_device=False,
            same_device_failure_domain=True,
            original_hot_state_unchanged=True,
            original_hot_state_sha256=old_id["sha256"],
            source_pins=pins,
            reason_classification="observed_USB_UAS_read_write_aborts_and_resets_with_intermittent_progress",
            evidence_sha256={name: digest for name, digest in EVIDENCE_PINS.items()},
            private_evidence_index_sha256=private_index["sha256"],
            raw_forensics_publicly_embedded=False,
            scientific_source_bytes_changed=False,
            stage_semantics="Original C07-C10 definitions, admission, drift and common checkpoint; H checkpoint dispatch is explicitly replaced in this process only.",
            operational_authority="New SSD publication and subsequent SSD full-restore closure; legacy external mirror/cleanup wording is superseded for storage only.",
            final_full_restore_required=True,
            final_restore_source_sha256=PINS["restore156.py"],
        )
        policy_id = save(POLICY, policy)
        barrier = sync_hot()
        full = H.package(HOT, full_cas=True)
        need(
            full["publication_text"] == initial["publication_text"],
            "HOT changed during C06 promotion verification",
        )
        H.verify_remote(full["latest"])
        legacy_unchanged(old_id["sha256"])
        save(
            EPOCH / "STATE-C06.json",
            dict(
                schema="origin156_ssd_checkpoint_state/v1",
                protocol=PROTOCOL,
                status="existing_C06_promoted_after_durable_full_CAS_verification",
                stage="C06",
                head=full["latest"]["head"],
                tree=full["latest"]["tree"],
                publication=full["latest"],
                publication_sha256=full["publication_sha"],
                backend=str(HOT),
                source_pins=pins,
                policy_sha256=policy_id["sha256"],
                original_hot_state_sha256=old_id["sha256"],
                original_hot_state_unchanged=True,
                usb_copy_complete=False,
                independent_physical_device=False,
                same_device_failure_domain=True,
                candidate_readmitted=False,
                checkpoint_repeated=False,
                historical_union_unique_objects=len(full["sizes"]),
                barrier=barrier,
                full_restore_completed=False,
            ),
        )
        adapter = SSDCheckpoint(
            H, common, pins, policy_id["sha256"], old_id["sha256"], full["latest"]
        )
        original = H.checkpoint
        H.checkpoint = adapter
        try:
            records = run_stages(
                modules["stage156"],
                modules["publish_remaining156"],
                modules["finalize_research156"],
                adapter,
            )
        finally:
            H.checkpoint = original
        sequence(20, 20)
        legacy_unchanged(old_id["sha256"])
        need(source_pins() == pins, "final source recheck failed")
        final = dict(
            schema="origin156_ssd_publication_complete/v1",
            status="twenty_stages_published_ssd_full_restore_pending",
            protocol=PROTOCOL,
            head=adapter.latest["head"],
            tree=adapter.latest["tree"],
            publication=adapter.latest,
            backend=str(HOT),
            source_pins=pins,
            policy_sha256=policy_id["sha256"],
            original_hot_state_sha256=old_id["sha256"],
            original_hot_state_unchanged=True,
            usb_copy_complete=False,
            independent_physical_device=False,
            same_device_failure_domain=True,
            publication_stages=20,
            drift_watchdog_stages=20,
            stage_order=list(ORDER),
            remaining_stage_receipts=records,
            private_evidence_index=private_index,
            scientific_trials_added=0,
            full_restore_completed=False,
            automatic_retry=False,
            next_required_action="pinned restore156.py C10 --backup-dir HOT; then honest SSD operational closure",
            finished_unix_ns=time.time_ns(),
        )
        output = save(EPOCH / "SSD_PUBLICATION_COMPLETE156.json", final)
        print(
            json.dumps(
                dict(status=final["status"], receipt=output, head=final["head"])
            ),
            flush=True,
        )
        return final
    except BaseException as error:
        observed = dict(
            schema="origin156_ssd_checkpoint_failure/v1",
            status="failed_preserve_all_evidence",
            error=repr(error),
            automatic_retry=False,
            usb_copy_complete=False,
            full_restore_completed=False,
            source_pins=pins,
            failed_unix_ns=time.time_ns(),
        )
        for key, path in (
            ("stage_lines", D / "STAGES156.jsonl"),
            ("hot_publication", HOT / "PUBLICATION156.jsonl"),
        ):
            try:
                raw, info = regular_bytes(path)
                values = [json.loads(x) for x in raw.decode().splitlines() if x]
                observed[key] = dict(
                    identity=info,
                    stages=[x["stage"] for x in values],
                    latest=values[-1],
                )
            except BaseException as nested:
                observed[key] = dict(unavailable=repr(nested))
        try:
            observed["legacy_state_unchanged"] = (
                identity(LEGACY_OPS / "STATE156.json")["sha256"] == old_id["sha256"]
            )
            save(EPOCH / "FAILURE156.json", observed)
        except BaseException as nested:
            observed["failure_receipt_error"] = repr(nested)
        print(json.dumps(observed), file=sys.stderr, flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--quiescent", action="store_true")
    args = parser.parse_args()
    if not (args.execute and args.quiescent):
        parser.error("requires explicit --execute --quiescent")
    execute()


if __name__ == "__main__":
    main()
