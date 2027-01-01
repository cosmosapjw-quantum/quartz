#!/usr/bin/env python3
"""Focused actual-consumer control; no scientific panel, fit or game credit."""

from pathlib import Path
import gzip
import hashlib
import json
import os
import resource
import sys
import time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin158_variance_reuse_run_20261206"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
BINARY = (
    ROOT.parent
    / "quartz_origin157_teacher_cache_run_20261206/integration157/1796498687534812664/mcts_demo157"
)
EXPECTED = "9847d014a312a264a34ffe0aa5b070a48ed1cca755bfa12415f762a32e543066"
OUT = RUN / "baseline158"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def child_cpu():
    value = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((value.ru_utime + value.ru_stime) * 1e9)


def main():
    if (OUT / "BASELINE158.json").exists():
        raise FileExistsError("completed baseline control already retained")
    OUT.mkdir(parents=True, exist_ok=True)
    cpu0, child0, wall0 = time.process_time_ns(), child_cpu(), time.perf_counter_ns()
    assert sha(BINARY) == EXPECTED
    assert (D / "RELEASE158.json").is_file()
    sys.path.insert(0, str(ROOT / "docs/research/quartz_consolidation_20261205"))
    import consolidation_runtime156 as relocation

    api = relocation.load_context(ROOT, DATA, OUT / "inherited_context")
    inherited_binary = str(api.BINARY)
    api.BINARY = BINARY
    rows = []
    for lane in ("tictactoe", "go5_cn"):
        native = api.Native(OUT / (lane + ".jsonl"))
        actual = Path(os.readlink(f"/proc/{native.p.pid}/exe"))
        assert actual.resolve() == BINARY.resolve() and sha(actual) == EXPECTED
        results = {}
        try:
            for label, arm in (("F", "cpu_fresh156"), ("M", "cpu_memory156")):
                state = native.open(lane, features=True)
                model = DATA / "frozen_models" / (lane + ".bin")
                result = native.search(
                    arm,
                    model,
                    8,
                    1580101,
                    resource="fixed_logical",
                    include_scores=True,
                )
                assert result["iterations"] == 8 and result["client_model_identity"][
                    "sha256"
                ] == sha(model)
                results[label] = result
            for field in ("policy", "chosen", "root_value", "root_action_scores"):
                assert results["F"][field] == results["M"][field], (lane, field)
        finally:
            life = native.close()
        assert life["exit_code"] == 0
        rows.append(
            dict(
                lane=lane,
                actual_executable=str(actual),
                binary_sha256=EXPECTED,
                fixed8_F_M_equivalent=True,
                results=results,
                native_process=life,
            )
        )
    compressed = []
    for path in sorted(OUT.glob("*.jsonl*")):
        if path.suffix == ".gz":
            continue
        raw = path.read_bytes()
        packed = Path(str(path) + ".gz")
        with packed.open("xb") as target:
            with gzip.GzipFile(
                filename="", fileobj=target, mode="wb", mtime=0
            ) as stream:
                stream.write(raw)
        assert gzip.decompress(packed.read_bytes()) == raw
        compressed.append(
            dict(
                path=str(packed),
                sha256=sha(packed),
                uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
                uncompressed_bytes=len(raw),
                independent_readback=True,
            )
        )
        path.unlink()
    result = dict(
        schema="origin158_corrected_consumer_baseline/v1",
        status="implementation_verified",
        source_sha256=sha(__file__),
        relocation_sha256=sha(relocation.__file__),
        inherited_driver_sha256=sha(api.__file__),
        model_helper_sha256=sha(api.L.__file__),
        release_sha256=sha(D / "RELEASE158.json"),
        contract_sha256=sha(D / "ENGINE_CONTRACT158.json"),
        inherited_binary_before_patch=inherited_binary,
        actual_binary=str(BINARY),
        binary_sha256=EXPECTED,
        controls=rows,
        compressed_logs=compressed,
        implementation_control_searches=4,
        scientific_queries=0,
        new_panels=0,
        new_fits=0,
        new_games=0,
        reused_controls="corrected157 Go ko/snapback/apply-undo and async controls retained by source identity",
        allin_cpu_ns=time.process_time_ns() - cpu0 + child_cpu() - child0,
        wall_ns=time.perf_counter_ns() - wall0,
        cost_scope="includes import/child cleanup/compression; excludes this final receipt write",
    )
    (OUT / "BASELINE158.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )
    print(
        "BASELINE158",
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "binary_sha256",
                    "implementation_control_searches",
                    "scientific_queries",
                    "new_fits",
                    "new_games",
                    "allin_cpu_ns",
                )
            }
        ),
    )


if __name__ == "__main__":
    main()
