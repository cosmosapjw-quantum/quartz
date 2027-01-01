"""Freeze the closed158 scientific-command cost set before C08 admission.

Later harness/review/restore receipts remain outside this immutable scientific
input snapshot. A repeated scientific command already present at the boundary
is still paid; a byte-identical receipt copied to another path is not a new run.
"""

from __future__ import annotations

import datetime
from collections import Counter
from pathlib import Path

from harness158 import ContractError, digest, file_record, read, verify_sources, write

SCHEMA = "origin158_science_command_snapshot/v1"
NAME = "SCIENCE_COMMAND_SNAPSHOT158.json"


def validate_command(record, engine_plan_sha256):
    if record["schema"] != "origin158_complete_command_cost/v1":
        raise ContractError("complete-command cost receipt schema changed")
    if record["engine_plan_sha256"] != engine_plan_sha256:
        raise ContractError("complete-command receipt uses a different engine plan")
    if (
        not isinstance(record["phase"], str)
        or not record["phase"]
        or type(record["exit_code"]) is not int
    ):
        raise ContractError("complete-command phase or exit status is invalid")
    for field in ("complete_cpu_ns", "command_wait4_cpu_ns", "launcher_self_cpu_ns"):
        if type(record[field]) is not int or record[field] < 0:
            raise ContractError(
                "complete command CPU clocks require nonnegative integer nanoseconds"
            )
    if (
        record["complete_cpu_ns"]
        != record["command_wait4_cpu_ns"] + record["launcher_self_cpu_ns"]
    ):
        raise ContractError("complete command CPU decomposition is inconsistent")


def member(identity, command):
    return {
        "receipt": identity,
        "phase": command["phase"],
        "exit_code": command["exit_code"],
        "complete_cpu_ns": command["complete_cpu_ns"],
    }


def validate_members(members, phase_contract):
    hashes, paths = set(), set()
    phases = set(phase_contract["scientific_phases"])
    required = set(phase_contract["required_successful_phases"])
    if not phases or not required.issubset(phases):
        raise ContractError("invalid scientific-command phase contract")
    for entry in members:
        identity = entry["receipt"]
        if identity["sha256"] in hashes:
            raise ContractError(
                "duplicate scientific-command receipt SHA; path alias is not another paid run"
            )
        if identity["path"] in paths:
            raise ContractError("duplicate scientific-command receipt path")
        hashes.add(identity["sha256"])
        paths.add(identity["path"])
        if entry["phase"] not in phases:
            raise ContractError(
                "receipt phase lies outside the frozen scientific command set"
            )
    observed = {entry["phase"] for entry in members}
    succeeded = {entry["phase"] for entry in members if entry["exit_code"] == 0}
    if observed != phases or not required.issubset(succeeded):
        raise ContractError(
            "scientific command set is incomplete at the requested closed boundary"
        )
    return {
        "receipts": len(members),
        "unique_receipt_contents": len(hashes),
        "complete_cpu_ns": sum(entry["complete_cpu_ns"] for entry in members),
        "attempts_by_phase": dict(
            sorted(Counter(entry["phase"] for entry in members).items())
        ),
        "statuses": dict(
            sorted(Counter(str(entry["exit_code"]) for entry in members).items())
        ),
        "failed_and_repeated_attempts_included": True,
        "same_receipt_path_aliases_counted_twice": False,
    }


def load_science_command_snapshot(api, *, expected_engine_plan=None):
    """Consume exact frozen members; deliberately do not inspect the live folder."""
    snapshot_ref = file_record(Path(api.RUN) / NAME)
    snapshot = read(snapshot_ref["path"])
    if (
        snapshot["schema"] != SCHEMA
        or snapshot["caller_declared_closed_boundary"] is not True
    ):
        raise ContractError(
            "scientific command snapshot schema or boundary declaration changed"
        )
    if (
        expected_engine_plan is not None
        and snapshot["engine_plan"] != expected_engine_plan
    ):
        raise ContractError(
            "scientific command snapshot is bound to a different engine plan"
        )
    records = snapshot["records"]
    totals = validate_members(records, snapshot["phase_contract"])
    if (
        snapshot["records_sha256"] != digest(records)
        or snapshot["totals"] != totals
        or snapshot["cutoff"]["included_receipt_count"] != len(records)
    ):
        raise ContractError("scientific command snapshot metadata is inconsistent")
    sources = [snapshot_ref, snapshot["engine_plan"], snapshot["snapshot_writer"]]
    sources += [entry["receipt"] for entry in records]
    verify_sources(sources)
    commands = []
    for entry in records:
        command = read(entry["receipt"]["path"])
        validate_command(command, snapshot["engine_plan"]["sha256"])
        if member(entry["receipt"], command) != entry:
            raise ContractError(
                "frozen scientific command metadata differs from its exact receipt"
            )
        commands.append((entry["receipt"], command))
    return {
        "snapshot": snapshot_ref,
        "commands": commands,
        "source_records": sources,
        "totals": totals,
        "cutoff": snapshot["cutoff"],
        "phase_contract": snapshot["phase_contract"],
    }


def freeze_science_command_snapshot(
    api, *, scientific_phases, required_successful_phases=None
):
    """Root calls this once after all scientific commands close and before C08.

    scientific_phases is an explicit caller-supplied set, including acquisition,
    training, head work, native/external deployment and their scientific summaries.
    Every existing success/failure/repeated attempt in those phases is retained.
    A second call validates and reuses the first snapshot without live discovery.
    """
    if isinstance(scientific_phases, str) or isinstance(
        required_successful_phases, str
    ):
        raise ContractError(
            "scientific phase contract requires collections of names, not one string"
        )
    phases = sorted(set(scientific_phases))
    required = (
        phases
        if required_successful_phases is None
        else sorted(set(required_successful_phases))
    )
    if not phases or any(not isinstance(phase, str) or not phase for phase in phases):
        raise ContractError("scientific phase names must be an explicit nonempty set")
    contract = {"scientific_phases": phases, "required_successful_phases": required}
    path = Path(api.RUN) / NAME
    engine_plan = file_record(Path(api.D) / "ENGINE_PLAN158.json")
    if path.exists():
        current = load_science_command_snapshot(api, expected_engine_plan=engine_plan)
        if current["phase_contract"] != contract:
            raise ContractError(
                "scientific cost snapshot is already frozen under another phase contract"
            )
        return {
            "status": "exact_snapshot_reuse",
            "snapshot": current["snapshot"],
            "totals": current["totals"],
            "cutoff": current["cutoff"],
        }
    records, excluded = [], []
    for receipt_path in sorted(
        (Path(api.RUN) / "complete_command_costs158").glob("*.json")
    ):
        identity = file_record(receipt_path)
        command = read(receipt_path)
        if command["phase"] in phases:
            validate_command(command, engine_plan["sha256"])
            records.append(member(identity, command))
        else:
            excluded.append(
                {
                    "phase": command["phase"],
                    "receipt": identity,
                    "reason": "outside caller-declared scientific phase set; separate cost accounting",
                }
            )
    records.sort(
        key=lambda entry: (entry["receipt"]["path"], entry["receipt"]["sha256"])
    )
    totals = validate_members(records, contract)
    value = {
        "schema": SCHEMA,
        "engine_plan": engine_plan,
        "phase_contract": contract,
        "caller_declared_closed_boundary": True,
        "cutoff": {
            "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "boundary": "all declared scientific phases closed, before first C08 materialization",
            "included_receipt_count": len(records),
            "selection": "explicit complete receipt identities at this boundary; no later live discovery",
        },
        "records": records,
        "records_sha256": digest(records),
        "totals": totals,
        "excluded_existing_receipts": excluded,
        "snapshot_writer": file_record(Path(__file__)),
        "later_harness_review_restore_costs": "separate receipts, not silently appended to scientific inputs",
        "immutability": "first snapshot is retained; corrections require an explicit versioned correction workflow",
    }
    write(path, value)
    checked = load_science_command_snapshot(api, expected_engine_plan=engine_plan)
    return {
        "status": "frozen",
        "snapshot": checked["snapshot"],
        "totals": checked["totals"],
        "cutoff": checked["cutoff"],
    }
