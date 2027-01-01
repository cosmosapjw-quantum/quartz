#!/usr/bin/env python3
"""Run the optional export, then bind its actual46 probe receipts to a summary."""

from pathlib import Path
import json
import subprocess
import sys
import time

from common156 import D, ROOT, RUN, PY, read, write, sha, env


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions enabled")
    source = D / "export_deployment156.py"
    assert (
        sha(source)
        == "a94a4ac5abdbd41e3646d4be9b05d7c4c652d5fafc379a072e59cdd3fe31fe74"
    )
    ops = ROOT.parent / "quartz_origin156_operations_20261205"
    output = D / "DEPLOYMENT_ACTUAL156.json"
    log = ops / "C09_DEPLOYMENT.log"
    assert not output.exists() and not log.exists(), (
        "preserve previous attempt for explicit diagnosis"
    )
    parent = RUN / "deployment156/probes"
    before = set(parent.glob("*/SUMMARY156.json"))
    command = [str(PY), "-B", "-u", str(source), "--probe"]
    started = time.monotonic()
    with log.open("x") as stream:
        process = subprocess.run(
            command, cwd=ROOT, env=env(), stdout=stream, stderr=subprocess.STDOUT
        )
    dispatch = dict(
        schema="origin156_deployment_dispatch/v1",
        command=command,
        exit_code=process.returncode,
        elapsed_wall_s=time.monotonic() - started,
        exporter_sha256=sha(source),
        runner_sha256=sha(__file__),
        log_sha256=sha(log),
    )
    write(ops / "C09_DEPLOYMENT_DISPATCH.json", dispatch)
    assert process.returncode == 0, (
        "export/probe failed; original log and any per-model receipts are preserved"
    )
    after = set(parent.glob("*/SUMMARY156.json"))
    created = after - before
    assert len(created) == 1, "exactly one new all-model probe summary is required"
    summary_path = created.pop()
    summary = read(summary_path)
    assert (
        summary["status"] == "implementation_verified"
        and summary["completed_probes"] == 46
    )
    assert (
        summary["new_fits"] == summary["new_games"] == 0
        and not summary["strength_evidence"]
    )
    manifest_path = D / "deployment156/MANIFEST156.json"
    assert sha(manifest_path) == summary["manifest"]["sha256"]
    assert manifest_path.stat().st_size == summary["manifest"]["bytes"]
    manifest = read(manifest_path)
    expected = {(row["lane"], row["seed"]) for row in manifest["entries"]}
    assert len(expected) == len(manifest["entries"]) == 46
    seen = set()
    for item in summary["receipts"]:
        path = Path(item["path"])
        assert path.parent == summary_path.parent and sha(path) == item["sha256"]
        assert path.stat().st_size == item["bytes"]
        record = read(path)
        key = (record["lane"], record["seed"])
        assert key in expected and key not in seen
        seen.add(key)
        assert (
            record["status"] == "implementation_verified"
            and record["arm"] == "cpu_fresh156"
        )
        assert record["new_fit"] is False and record["strength_evidence"] is False
        assert record["deployment_manifest"]["sha256"] == summary["manifest"]["sha256"]
        assert record["native_process"]["exit_code"] == 0
        assert record["search"]["controller156"]["memory_admit"] is False
    assert seen == expected
    value = dict(
        schema="origin156_actual_optional_M_student_deployment/v1",
        status="implementation_verified",
        completed_probes=46,
        manifest_sha256=summary["manifest"]["sha256"],
        manifest=dict(
            path=str(manifest_path),
            sha256=sha(manifest_path),
            bytes=manifest_path.stat().st_size,
        ),
        source_summary=dict(
            path=str(summary_path),
            sha256=sha(summary_path),
            bytes=summary_path.stat().st_size,
        ),
        probe_receipts=summary["receipts"],
        model_payload_bytes=manifest["model_payload_bytes"],
        all_preregistered_seeds_exported=True,
        new_scientific_fits=summary["new_fits"],
        new_scientific_games=summary["new_games"],
        native_implementation_queries=46,
        new_strength_evidence=False,
        default_promotion=False,
        allocation_credit=False,
        dispatch=dispatch,
        timing_scope="Implementation availability checks while an independent earlier HOT snapshot may mirror; no new benchmark inference",
    )
    write(output, value)
    print(
        json.dumps(
            {
                k: value[k]
                for k in (
                    "status",
                    "completed_probes",
                    "model_payload_bytes",
                    "manifest_sha256",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
