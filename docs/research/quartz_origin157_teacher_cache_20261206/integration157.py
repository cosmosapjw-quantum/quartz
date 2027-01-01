#!/usr/bin/env python3
"""Build the actual default-feature production binary and probe its boundary.

One offline/locked build; no dependency/source edits. The frozen campaign's
retained156 executable remains untouched. Run only after the Go fixture is green.
"""

from pathlib import Path
import argparse, hashlib, json, os, resource, shutil, signal, subprocess, sys, time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin157_teacher_cache_run_20261206"
CACHE = ROOT.parent / "quartz157_build_cache_20261206"
TOOLCHAIN = Path(
    "/home/cosmosapjw/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
)
OLD = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/mcts_demo156"
)
OLD_SHA = "2c7ab094852e6044e72aeb8c86767e37d8f162b63de5d96a3f7323bc93a7e50e"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def source_manifest():
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / ".cargo/config.toml"]
    paths.extend(p for p in (ROOT / "src").rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--go-input", type=Path, default=D / "GO_SNAPBACK_INPUT157.json"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT.parent / "quartz157_pending_integration_20261206",
    )
    args = parser.parse_args()
    assert sha(OLD) == OLD_SHA
    inputs = json.loads(args.go_input.read_text())
    output_root = args.output_root.resolve()
    assert not output_root.is_relative_to(RUN), (
        "C07 backup requires pending output outside the frozen RUN"
    )
    dest = output_root / str(time.time_ns())
    dest.mkdir(parents=True, exist_ok=False)
    before = source_manifest()
    for rel, h in before.items():
        target = dest / "source_snapshot" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
        assert sha(target) == h
    shutil.copyfile(args.go_input, dest / "GO_SNAPBACK_INPUT157.json")
    env = {
        **os.environ,
        "PATH": str(TOOLCHAIN) + ":" + os.environ.get("PATH", ""),
        "CARGO_HOME": "/home/cosmosapjw/.cargo",
        "CARGO_TARGET_DIR": str(CACHE / "target"),
        "CARGO_BUILD_JOBS": "2",
        "CARGO_NET_OFFLINE": "true",
        "RUSTC": str(TOOLCHAIN / "rustc"),
        "RUSTDOC": str(TOOLCHAIN / "rustdoc"),
    }
    command = [
        str(TOOLCHAIN / "cargo"),
        "build",
        "--offline",
        "--locked",
        "--release",
        "--bin",
        "mcts_demo",
        "-j",
        "2",
    ]
    result = {
        "schema": "origin157_production_integration/v1",
        "status": "running",
        "producer_sha256": sha(__file__),
        "go_input_sha256": sha(args.go_input),
        "source_manifest": before,
        "source_snapshot": str(dest / "source_snapshot"),
        "build_command": command,
        "build_cwd": str(ROOT),
        "features": "default=[]; ONNX and idea-foundry disabled",
        "cargo_home": env["CARGO_HOME"],
        "compiler_cache": env["CARGO_TARGET_DIR"],
        "rustc": subprocess.check_output(
            [str(TOOLCHAIN / "rustc"), "--version"], text=True
        ).strip(),
        "cargo": subprocess.check_output(
            [str(TOOLCHAIN / "cargo"), "--version"], text=True
        ).strip(),
        "retained156_sha256_before": sha(OLD),
        "probes": {},
        "scope": "actual full production binary integration only; frozen156 campaign outcomes and timings unchanged",
    }
    result["head_at_build"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    print(
        json.dumps(
            {
                "stage": "integration_build_started",
                "output": str(dest),
                "go_sha256": before["src/games/go.rs"],
                "async_sha256": before["src/mcts_server.rs"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        with (
            (dest / "build.stdout").open("wb") as out,
            (dest / "build.stderr").open("wb") as err,
        ):
            p = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            try:
                code = p.wait(timeout=360)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                code = "timeout360"
        result["build_exit"] = code
        result["build_stdout_sha256"] = sha(dest / "build.stdout")
        result["build_stderr_sha256"] = sha(dest / "build.stderr")
        assert source_manifest() == before, (
            "production source changed during full build"
        )
        if code != 0:
            result["status"] = "blocked_build"
            result["build_error_tail"] = (dest / "build.stderr").read_text(
                errors="replace"
            )[-6000:]
            return 2
        compiled = CACHE / "target/release/mcts_demo"
        binary = dest / "mcts_demo157"
        shutil.copyfile(compiled, binary)
        binary.chmod(compiled.stat().st_mode)
        assert sha(compiled) == sha(binary)
        result["binary"] = {
            "path": str(binary),
            "sha256": sha(binary),
            "bytes": binary.stat().st_size,
        }
        sys.path.insert(0, str(D))
        import research157 as r

        r.guard()
        result["python_consumers"] = {
            str(Path(m.__file__).resolve()): sha(m.__file__) for m in (r, r.R0, r.L)
        }
        # The exact JSON field contract is finalized from the source-bound Go
        # diagnosis before the single authorized integration execution.
        history = inputs["history"]
        action = inputs["failed_native_action"]
        native = r.L.Native(binary=binary, log=dest / "go_snapback.jsonl", timeout=30)
        try:
            state = native.open(
                inputs["lane"], history, inputs["initial_options"], features=False
            )
            assert state["metadata"]["board"] == inputs["native_before_board"]
            assert state["native_hash"] == inputs["native_before_hash"]
            assert state["current_player"] == inputs["native_before_player"]
            assert any(row["move_id"] == action for row in state["legal"])
            after = native.step(action, features=False)
            assert after["metadata"]["board"] == inputs["gnu_after_board"]
            assert after["native_hash"] == inputs["native_proposed_hash"]
            assert after["current_player"] == inputs["native_after_player"]
            assert after["metadata"]["ko_point"] == inputs["expected_repaired_ko_point"]
            result["probes"]["go_snapback"] = {
                "history_plies": len(history),
                "action": action,
                "before_hash": state["native_hash"],
                "after_hash": after["native_hash"],
                "before_player": state["current_player"],
                "after_player": after["current_player"],
                "ko_point_after": after["metadata"]["ko_point"],
                "GNU_expected_board_equal": True,
            }
        finally:
            life = native.close()
        assert life["exit_code"] == 0
        result["probes"]["go_snapback"]["native_process"] = life
        # The existing source-bound binding/search client is reused with only
        # this isolated process's executable path changed.
        old_binary = r.R0.BINARY
        r.R0.BINARY = binary
        native = None
        try:
            native = r.Native(dest / "gomoku7_search.jsonl")
            model = r.model("gomoku7", 1575101, "PC")
            fit = r.read(model.with_suffix(".fit.json"))
            assert fit["final_sha256"] == sha(model) and fit["plan_sha256"] == sha(
                r.PLAN
            )
            state = native.open("gomoku7", [], features=True)
            answer = native.search(
                "cpu_fresh156", model, 16, 1579001, resource="fixed_logical"
            )
            assert answer["iterations"] == 16
            assert any(
                q["move_id"] == answer["chosen"]["move_id"] for q in state["legal"]
            )
            result["probes"]["gomoku7_model_bind_search"] = {
                "model_sha256": sha(model),
                "label": "PC",
                "seed": 1575101,
                "iterations": answer["iterations"],
                "chosen": answer["chosen"],
                "root_value": answer["root_value"],
                "client_validation": "existing source-bound Native.search validations passed",
            }
        finally:
            if native is not None:
                life = native.close()
            r.R0.BINARY = old_binary
        assert life["exit_code"] == 0
        result["probes"]["gomoku7_model_bind_search"]["native_process"] = life
        assert source_manifest() == before, (
            "production source changed during integration probes"
        )
        assert sha(OLD) == OLD_SHA, "retained156 binary changed during integration"
        result["status"] = "pass_scoped"
        return 0
    except Exception as error:
        result["status"] = "failed"
        result["error"] = repr(error)
        import traceback

        result["traceback"] = traceback.format_exc()
        return 1
    finally:
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        result["source_unchanged"] = source_manifest() == before
        result["retained156_sha256_after"] = sha(OLD)
        result["retained156_unchanged"] = result["retained156_sha256_after"] == OLD_SHA
        result["waited_tree_cpu_ns"] = round(
            (
                (after.ru_utime + after.ru_stime)
                - (children.ru_utime + children.ru_stime)
            )
            * 1e9
        )
        result["wrapper_cpu_ns"] = time.process_time_ns() - c0
        result["wall_ns"] = time.perf_counter_ns() - w0
        result["cost_boundary"] = (
            "complete waited build/probe process trees; nested fixture/campaign timing is not added"
        )
        result["path"] = str(dest / "INTEGRATION157.json")
        write(dest / "INTEGRATION157.json", result)
        write(
            output_root / "LATEST157.json",
            {
                "path": result["path"],
                "sha256": sha(dest / "INTEGRATION157.json"),
                "status": result["status"],
            },
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "path": result["path"],
                    "build_exit": result.get("build_exit"),
                    "binary": result.get("binary"),
                    "error": result.get("error"),
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
