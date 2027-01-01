"""Persistent native allocation transport with unchanged sampled-head math.

This separate rescue study reuses shadow157's actual training functions and
source-bound arrays. Every frame must reproduce the saved one-shot native
output, excluding its elapsed timer. Existing research artifacts are immutable.
"""

from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import selectors
import subprocess
import sys

import shadow157 as S


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return S._sha(path)


def identity(path):
    p = Path(path)
    return {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}


def comparable(value):
    return {k: v for k, v in value.items() if k != "elapsed_ns"}


def kernel_identity():
    old = Path(__file__).with_name("allocation157.rs")
    new = Path(__file__).with_name("allocation_stream157.rs")
    original, stream = old.read_text(), new.read_text()
    old_helpers = original[original.index("fn sum(") : original.index("fn execute()")]
    new_helpers = stream.split("// BEGIN EXACT ALLOCATION157 HELPERS\n", 1)[1].split(
        "// END EXACT ALLOCATION157 HELPERS\n", 1
    )[0]
    start = "    let mut tokens = input.split_whitespace();"
    old_math = original[original.index(start) : original.index("    println!(concat!(")]
    new_math = stream.split("// BEGIN EXACT ALLOCATION157 COMPUTATION\n", 1)[1].split(
        "// END EXACT ALLOCATION157 COMPUTATION\n", 1
    )[0]
    old_format = original[
        original.index("    println!(concat!(") : original.index("    Ok(())\n}")
    ]
    new_format = stream[
        stream.index("    let output = format!(concat!(") : stream.index(
            "    Ok(output)\n}"
        )
    ]
    if old_helpers != new_helpers or old_math != new_math:
        raise ValueError(
            "stream mathematical kernel differs from the retained one-shot source"
        )
    if (
        old_format.replace(
            "    println!(concat!(", "    let output = format!(concat!(", 1
        )
        != new_format
    ):
        raise ValueError(
            "stream output formatting differs beyond returned-string transport"
        )
    return {
        "original": identity(old),
        "stream": identity(new),
        "helper_block_sha256": hashlib.sha256(old_helpers.encode()).hexdigest(),
        "computation_block_sha256": hashlib.sha256(old_math.encode()).hexdigest(),
        "helper_and_computation_bytes_equal": True,
        "format_change": "println! to format!, returning one response string; same fields and arithmetic",
    }


def ensure_binary(api):
    directory = api.RUN / "stream157"
    directory.mkdir(exist_ok=True)
    kernel = kernel_identity()
    path = directory / "BUILD157.json"
    binary = directory / "allocation_stream157"
    if path.exists():
        old = read(path)
        if old["kernel"] != kernel or old["binary_sha256"] != sha(binary):
            raise ValueError("persistent allocator build identity changed")
        return binary, old
    before = S._stamp()
    cmd = [
        "rustc",
        "-O",
        "--edition=2021",
        str(Path(__file__).with_name("allocation_stream157.rs")),
        "-o",
        str(binary),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    (directory / "BUILD157.log").write_text(proc.stdout + proc.stderr)
    proc.check_returncode()
    value = {
        "schema": "origin157_stream_build/v1",
        "kernel": kernel,
        "command": cmd,
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "binary_sha256": sha(binary),
        "cost": S._elapsed(before),
    }
    S._write(path, value)
    return binary, value


class Stream:
    def __init__(self, binary, references):
        self.binary = Path(binary)
        self.references = references
        self.index = 0
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.proc.stdout, selectors.EVENT_READ)
        self.closed = False

    def run(self, argv, *, input, text, capture_output, check):
        if argv != [str(self.binary)] or not (text and capture_output and check):
            raise ValueError("unexpected subprocess contract in inherited allocator")
        if self.index >= len(self.references):
            raise ValueError("too many native allocation frames")
        reference = self.references[self.index]
        if input != reference["input"]:
            raise AssertionError(
                f"current-gradient input bytes differ at step {self.index + 1}"
            )
        # split_whitespace sees exactly the same tokens; one frame per line.
        frame = " ".join(input.split()) + "\n"
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()
        if not self.selector.select(timeout=30):
            raise TimeoutError("native stream did not respond within 30 seconds")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(
                "native stream closed without a response: " + self.proc.stderr.read()
            )
        result = json.loads(line)
        if comparable(result) != comparable(reference["output"]):
            raise AssertionError(
                f"native probability/metric parity failed at step {self.index + 1}"
            )
        self.index += 1
        return subprocess.CompletedProcess(argv, 0, stdout=line, stderr="")

    def close(self, require_complete=True):
        if self.closed:
            return
        self.proc.stdin.close()
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.selector.close()
            self.closed = True
        stderr = self.proc.stderr.read()
        self.proc.stdout.close()
        self.proc.stderr.close()
        if code != 0 or stderr:
            raise RuntimeError(f"native stream exit={code}, stderr={stderr!r}")
        if require_complete and self.index != len(self.references):
            raise AssertionError(
                "stream closed before all recorded frames were consumed"
            )


def run_lane(api, binary, lane, producer):
    import numpy as np

    torch = api.L.torch_runtime()
    before = S._stamp()
    original = api.RUN / "shadow157" / lane
    original_report = read(original / "REPORT157.json")
    for name, expected in original_report["archives"].items():
        if sha(original / name) != expected:
            raise ValueError("original shadow archive changed")
    source = {
        "producer": producer,
        "plan_sha256": sha(api.PLAN),
        "original_report": identity(original / "REPORT157.json"),
        "original_heads": identity(original / "HEADS157.npz"),
        "original_calls": identity(original / "ALLOCATION_CALLS157.jsonl"),
    }
    dest = api.RUN / "stream157" / lane
    report_path = dest / "REPORT157.json"
    if report_path.exists():
        old = read(report_path)
        if old["source"] != source:
            raise ValueError("stream lane source identity changed")
        for name, expected in old["archives"].items():
            if sha(dest / name) != expected:
                raise ValueError("stream lane archive changed")
        return old
    dest.mkdir(exist_ok=True)
    with np.load(original / "HEADS157.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    h = torch.from_numpy(arrays["H_train"])
    mask = torch.from_numpy(arrays["mask_train"])
    target = torch.from_numpy(arrays["target_M"])
    initial = torch.from_numpy(arrays["W_initial"])
    costs = arrays["teacher_cpu_costs"].tolist()
    uniforms = arrays["common_uniforms"].tolist()
    references = [
        json.loads(line)
        for line in (original / "ALLOCATION_CALLS157.jsonl").read_text().splitlines()
    ]
    if len(references) != S.STEPS or [x["step"] for x in references] != list(
        range(1, S.STEPS + 1)
    ):
        raise ValueError("original allocation trace incomplete")
    setup = S._elapsed(before)
    phase_before = S._stamp()
    server = Stream(binary, references)
    original_subprocess = S.subprocess
    try:
        # Rebind only this module's transport reference; no source file or
        # global subprocess module is changed. All gradient/SGD functions stay.
        S.subprocess = SimpleNamespace(run=server.run)
        with torch.no_grad():
            body = S._sampled_head(
                torch,
                binary,
                h,
                mask,
                target,
                initial,
                costs,
                uniforms,
                "costvar",
                dest / "ALLOCATION_CALLS157.jsonl",
            )
        server.close()
    except BaseException:
        if not server.closed:
            try:
                server.close(require_complete=False)
            except BaseException:
                if server.proc.poll() is None:
                    server.proc.kill()
                    server.proc.wait()
        raise
    finally:
        S.subprocess = original_subprocess
    phase_cost = S._elapsed(phase_before)
    weights = body.pop("_W")
    original_weights = arrays["W_sample_costvar"]
    head_bytes_equal = weights.numpy().tobytes() == original_weights.tobytes()
    trajectory_equal = body["trace"] == original_report["sampled"]["costvar"]["trace"]
    if not head_bytes_equal or not trajectory_equal:
        raise AssertionError("persistent transport changed the sampled-head trajectory")
    evaluation = {}
    with torch.no_grad():
        for split in ("calibration", "test"):
            evaluation[split] = S._evaluation(
                torch,
                torch.from_numpy(arrays["H_" + split]),
                torch.from_numpy(arrays["mask_" + split]),
                torch.from_numpy(arrays["reference_" + split]),
                weights,
            )
    if evaluation != original_report["evaluation"]["sample_costvar"]:
        raise AssertionError(
            "persistent transport changed heldout direct-output bytes/metrics"
        )
    np.savez_compressed(dest / "HEAD157.npz", W_sample_costvar_stream=weights.numpy())
    old_cpu = original_report["sampled"]["costvar"]["cost"]["cpu_ns"]
    if old_cpu <= 0 or phase_cost["cpu_ns"] <= 0:
        raise ValueError("nonpositive measured allocation phase cost")
    result = {
        "schema": "origin157_stream_lane/v1",
        "status": "completed",
        "lane": lane,
        "source": source,
        "setup_cost": setup,
        "phase_cost": phase_cost,
        "oneshot_reference_phase_cpu_ns": old_cpu,
        "stream_over_oneshot_cpu_ratio": phase_cost["cpu_ns"] / old_cpu,
        "relative_cpu_saving": 1 - phase_cost["cpu_ns"] / old_cpu,
        "native_frames": server.index,
        "native_process_starts": 1,
        "head_updates": S.STEPS,
        "all_native_metrics_equal_excluding_elapsed": True,
        "all_current_gradient_input_bytes_equal": True,
        "trajectory_equal": trajectory_equal,
        "head_bytes_equal": head_bytes_equal,
        "head_array_sha256": hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
        "evaluation_equal": True,
        "evaluation": evaluation,
        "sampled_body": body,
        "phase_cost_boundary": "server start, 48 original Gram/scoring/allocation/SGD steps, per-frame exact-parity audit, original call-log write, server close/wait; live child CPU collected after wait",
        "nested_timing_caveat": "sampled_body per-query CPU omits the still-running child; use phase_cost, never sum nested timers",
        "comparison_scope": "same 48-update sampled-head phase, one-shot historical isolated run versus current stream run; setup/build separately charged, no uniform-sampler speed claim",
        "archives": {
            p.name: sha(p)
            for p in (dest / "HEAD157.npz", dest / "ALLOCATION_CALLS157.jsonl")
        },
        "allin_cost_through_archives": S._elapsed(before),
    }
    S._write(report_path, result)
    print("STREAM157", lane, result["stream_over_oneshot_cpu_ratio"], flush=True)
    return result


def run(api):
    before = S._stamp()
    api.guard()
    binary, build = ensure_binary(api)
    original_summary_path = api.RUN / "shadow157/SHADOW157.json"
    original = read(original_summary_path)
    if (
        original["totals"]["lanes"] != 23
        or original["totals"]["native_sampler_calls"] != 1104
    ):
        raise ValueError("complete original shadow required")
    producer = {
        p.name: sha(p)
        for p in (
            Path(__file__),
            Path(S.__file__),
            Path(__file__).with_name("allocation157.rs"),
            Path(__file__).with_name("allocation_stream157.rs"),
        )
    }
    producer["binary_sha256"] = sha(binary)
    if (
        producer["allocation157.rs"] != original["producer"]["allocation157.rs"]
        or producer["shadow157.py"] != original["producer"]["shadow157.py"]
    ):
        raise ValueError("original one-shot producer source changed")
    source = {
        "producer": producer,
        "original_shadow": identity(original_summary_path),
        "plan_sha256": sha(api.PLAN),
    }
    summary_path = api.RUN / "stream157/STREAM157.json"
    if summary_path.exists():
        old = read(summary_path)
        if old["source"] != source or set(old["reports"]) != set(api.lanes()):
            raise ValueError("completed stream source changed")
        for lane, expected in old["reports"].items():
            if sha(api.RUN / "stream157" / lane / "REPORT157.json") != expected:
                raise ValueError("completed stream report changed")
            run_lane(api, binary, lane, producer)
        return old
    rows = [run_lane(api, binary, lane, producer) for lane in api.lanes()]
    family = {
        name: [r for r in rows if api.family(r["lane"]) == name]
        for name in ("tictactoe", "chess", "go", "gomoku", "connect4", "hex")
    }
    if any(not values for values in family.values()):
        raise ValueError("stream study missing a game family")
    gains = {
        name: sum(x["relative_cpu_saving"] for x in values) / len(values)
        for name, values in family.items()
    }
    result = {
        "schema": "origin157_stream_summary/v1",
        "status": "completed",
        "source": source,
        "build": build,
        "lanes": len(rows),
        "new_sampled_head_fits": len(rows),
        "new_head_updates": sum(r["head_updates"] for r in rows),
        "native_process_starts": sum(r["native_process_starts"] for r in rows),
        "native_frames": sum(r["native_frames"] for r in rows),
        "all_heads_and_trajectories_exact": all(
            r["head_bytes_equal"] and r["trajectory_equal"] for r in rows
        ),
        "family_relative_cpu_saving": gains,
        "macro_relative_cpu_saving": sum(gains.values()) / len(gains),
        "lane_stream_over_oneshot_cpu_ratio": {
            r["lane"]: r["stream_over_oneshot_cpu_ratio"] for r in rows
        },
        "reports": {
            r["lane"]: sha(api.RUN / "stream157" / r["lane"] / "REPORT157.json")
            for r in rows
        },
        "materialized_lane_cost_plus_build": S._sum_costs(
            [build["cost"]] + [r["allin_cost_through_archives"] for r in rows]
        ),
        "summary_creation_invocation_cost": S._elapsed(before),
        "learning_or_strength_credit": False,
        "claim_scope": "exact same sampled-head trajectory with persistent native transport; actual measured phase cost against historical one-shot consumer only",
    }
    S._write(summary_path, result)
    return result


def self_test(api):
    binary, build = ensure_binary(api)
    original = api.RUN / "shadow157/allocation157"
    problems = [
        "2 1 .2\n.5 1 2\n.5 4 -1\n",
        "2 1 .2\n.5 1 1\n.5 4 -1\n",
        "2 1 .2\n.5 1 0\n.5 4 0\n",
    ]
    references = [
        {
            "input": raw,
            "output": json.loads(
                subprocess.check_output([str(original)], input=raw, text=True)
            ),
        }
        for raw in problems
    ]
    session = Stream(binary, references)
    for row in references:
        session.run(
            [str(binary)],
            input=row["input"],
            text=True,
            capture_output=True,
            check=True,
        )
    session.close()
    for raw in ("1 1 .2 1 -1 0\n", "1 1 .2 1 1 0"):
        result = subprocess.run(
            [str(binary)], input=raw, text=True, capture_output=True
        )
        if result.returncode != 2 or result.stdout:
            raise AssertionError("invalid/truncated stream frame did not fail closed")
    result = {
        "schema": "origin157_stream_self_test/v1",
        "status": "passed",
        "build": build,
        "three_valid_frames_match_oneshot_exactly": True,
        "invalid_and_truncated_frames_fail_closed": True,
        "synthetic_tests_are_campaign_performance_evidence": False,
    }
    S._write(api.RUN / "stream157/SELF_TEST157.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("self-test", "run"))
    args = parser.parse_args()
    import research157 as api

    print(
        json.dumps(
            self_test(api) if args.command == "self-test" else run(api), sort_keys=True
        )
    )
