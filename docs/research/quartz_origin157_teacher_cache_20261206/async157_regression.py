"""Build a source-bound native denied-admission regression, then record red/green.

The fixture compiles exact current production engine, broker and tick slices.
It supplies no broker replies and deliberately skips broker shutdown on exit.
"""

from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["red", "green"], required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cargo-cache",
        type=Path,
        default=Path(
            "/home/cosmosapjw/FRG_HoTT/quartz_focus20261205/fixtures/async_credit_20261205/cargo_home"
        ),
    )
    args = parser.parse_args()
    docs = Path(__file__).resolve().parent
    repo = docs.parents[2]
    runtime = repo.parent / "quartz_origin157_teacher_cache_run_20261206" / "async157"
    dest = runtime / (args.phase + "_" + str(time.time_ns()))
    dest.mkdir(parents=True, exist_ok=False)
    server = repo / "src/mcts_server.rs"
    source = server.read_text()
    git = lambda *a: subprocess.check_output(["git", *a], cwd=repo, text=True).strip()
    initial_head, initial_server = git("rev-parse", "HEAD"), sha(server)
    snapshot = dest / "source_snapshot"
    snapshot.mkdir()
    for directory in ["mcts", "games"]:
        shutil.copytree(repo / "src" / directory, snapshot / directory)
    for name in ["game.rs", "simd_utils.rs"]:
        shutil.copyfile(repo / "src" / name, snapshot / name)
    manifest = []
    for path in sorted(snapshot.rglob("*")):
        if path.is_file():
            rel = path.relative_to(snapshot)
            assert path.read_bytes() == (repo / "src" / rel).read_bytes()
            manifest.append(
                {
                    "path": "src/" + str(rel),
                    "bytes": path.stat().st_size,
                    "sha256": sha(path),
                }
            )

    def extract(start, end):
        assert source.count(start) == source.count(end) == 1
        return source[source.index(start) : source.index(end)]

    pieces = {
        "credit_and_job_exact.rs": extract(
            "struct GlobalInflightCredit {", "\nfn build_async_result_value<"
        ),
        "tick_counters_exact.rs": extract(
            "struct TickCounters {",
            "\n/// Process one tick of a single async batch job",
        ),
        "process_job_tick_exact.rs": extract(
            "fn process_job_tick<'credit, G: GameState>(",
            "\n/// Adaptive backoff for idle spins:",
        ),
    }
    for name, text in pieces.items():
        (dest / name).write_text(text)
    for origin, target in [
        ("async157_fixture.rs", "fixture.rs"),
        ("async157_Cargo.toml", "Cargo.toml"),
        ("async157_Cargo.lock", "Cargo.lock"),
    ]:
        shutil.copyfile(docs / origin, dest / target)
    (dest / "main.rs").write_text("""#![recursion_limit="256"]
#![allow(dead_code, unused_imports, unused_variables, unused_mut)]
#[path="source_snapshot/game.rs"] mod game;
#[path="source_snapshot/games/mod.rs"] mod games;
#[path="source_snapshot/simd_utils.rs"] mod simd_utils;
#[path="source_snapshot/mcts/mod.rs"] mod mcts;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::game::GameState;
use crate::mcts::{MctsEngine, PreparedIteration};
use crate::mcts::eval::{AsyncEvalTicket, BatchStdioEval};
include!("credit_and_job_exact.rs");
include!("tick_counters_exact.rs");
include!("process_job_tick_exact.rs");
include!("fixture.rs");
""")
    cargo_home = runtime / "cargo_home"
    if not cargo_home.exists():
        shutil.copytree(args.cargo_cache, cargo_home)
    toolchain = Path(
        "/home/cosmosapjw/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
    )
    env = dict(
        os.environ,
        PATH=str(toolchain) + ":/usr/bin:/bin",
        CARGO_HOME=str(cargo_home),
        CARGO_TARGET_DIR=str(runtime / "target"),
        CARGO_BUILD_JOBS="2",
        CARGO_NET_OFFLINE="true",
        RUSTC=str(toolchain / "rustc"),
        RUSTDOC=str(toolchain / "rustdoc"),
    )
    command = [
        str(toolchain / "cargo"),
        "build",
        "--offline",
        "--locked",
        "--manifest-path",
        str(dest / "Cargo.toml"),
        "-j",
        "2",
    ]
    receipt = {
        "schema": "origin157_async_red_green/v1",
        "phase": args.phase,
        "repo": str(repo),
        "head_at_snapshot": initial_head,
        "server_sha256": initial_server,
        "fixture_sha256": sha(docs / "async157_fixture.rs"),
        "runner_sha256": sha(__file__),
        "cargo_lock_sha256": sha(dest / "Cargo.lock"),
        "source_manifest": manifest,
        "exact_slices": {name: sha(dest / name) for name in pieces},
        "build_command": command,
        "runtime": str(dest),
        "offline": True,
        "build_jobs": 2,
        "rustc": subprocess.check_output(
            [str(toolchain / "rustc"), "--version"], text=True
        ).strip(),
        "cargo": subprocess.check_output(
            [str(toolchain / "cargo"), "--version"], text=True
        ).strip(),
    }
    start = time.monotonic()
    with (
        (dest / "build.stdout").open("wb") as out,
        (dest / "build.stderr").open("wb") as err,
    ):
        try:
            result = subprocess.run(
                command, cwd=dest, env=env, stdout=out, stderr=err, timeout=360
            )
            receipt["build_exit"] = result.returncode
        except subprocess.TimeoutExpired:
            receipt["build_exit"] = "timeout360"
    receipt["build_seconds"] = time.monotonic() - start
    if receipt["build_exit"] == 0:
        compiled = runtime / "target/debug/quartz_async_credit_fixture"
        binary = dest / "quartz_async_credit_fixture"
        shutil.copyfile(compiled, binary)
        binary.chmod(compiled.stat().st_mode)
        assert sha(binary) == sha(compiled)
        receipt["retained_binary_path"] = str(binary)
        receipt["binary_sha256"] = sha(binary)
        start = time.monotonic()
        with (
            (dest / "run.stdout.bin").open("wb") as out,
            (dest / "run.stderr").open("wb") as err,
        ):
            process = subprocess.Popen(
                [str(binary)],
                cwd=dest,
                env={"PATH": "/usr/bin:/bin"},
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=err,
            )
            try:
                receipt["run_exit"] = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                receipt["run_exit"] = "timeout15"
            finally:
                process.stdin.close()
        receipt["run_seconds"] = time.monotonic() - start
        receipt["observations"] = []
        for line in (dest / "run.stderr").read_text(errors="replace").splitlines():
            if line.startswith("ASYNC157_RESULT="):
                receipt["native_result"] = json.loads(line.split("=", 1)[1])
            elif line.startswith("ASYNC157_OBSERVATION="):
                receipt["observations"].append(json.loads(line.split("=", 1)[1]))
            elif line.startswith("ASYNC157_ASSERTION_FAILURE:"):
                receipt["assertion_failure"] = line
        if "assertion_failure" in receipt:
            receipt["assertion_failure"] = (
                (dest / "run.stderr")
                .read_text(errors="replace")
                .split("ASYNC157_ASSERTION_FAILURE:", 1)[1]
                .strip()
            )
    receipt["server_unchanged_during_run"] = sha(server) == initial_server
    receipt["input_hashes"] = {p.name: sha(p) for p in dest.iterdir() if p.is_file()}
    if args.phase == "red":
        observation = receipt.get("observations", [{}])[0]
        edge = observation.get("nodes", [{"edge": {}}])[0]["edge"]
        accepted = (
            receipt["build_exit"] == 0
            and receipt.get("run_exit") == 101
            and edge.get("virtual_visits") == 3
            and edge.get("owned_virtual_visits") == 2
            and observation.get("pending") == 2
            and observation.get("remaining_credit") == 0
            and "reservation conservation" in receipt.get("assertion_failure", "")
        )
        receipt["status"] = (
            "expected_behavioral_failure_confirmed" if accepted else "red_not_confirmed"
        )
    else:
        accepted = (
            receipt["build_exit"] == 0
            and receipt.get("run_exit") == 0
            and receipt.get("native_result", {}).get("status") == "pass_scoped"
        )
        receipt["status"] = "pass_scoped" if accepted else "green_failed"
    accepted = accepted and receipt["server_unchanged_during_run"]
    output = args.output or docs / f"ASYNC_{args.phase.upper()}157.json"
    serialized = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    output.write_text(serialized)
    (dest / "execution_receipt.json").write_text(serialized)
    print(
        json.dumps(
            {
                k: receipt.get(k)
                for k in [
                    "phase",
                    "status",
                    "build_exit",
                    "run_exit",
                    "build_seconds",
                    "run_seconds",
                    "server_sha256",
                    "assertion_failure",
                ]
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not accepted:
        print((dest / "build.stderr").read_text(errors="replace")[-6000:])
        if (dest / "run.stderr").exists():
            print((dest / "run.stderr").read_text(errors="replace")[-3000:])
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
