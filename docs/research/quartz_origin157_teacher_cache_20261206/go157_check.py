#!/usr/bin/env python3
"""Build/run exact production Go snapshots and apply the scoped ko correction."""

from pathlib import Path
import argparse, datetime, difflib, hashlib, json, os, shutil, subprocess, time
from common157 import D, ROOT, RUN, read, write, sha

# C07 snapshots RUN; generate repair receipts outside that immutable snapshot.
OUT = ROOT.parent / "quartz157_pending_go_20261206"
SEED = RUN / "async157/green_1796494660766058123"
CACHE = ROOT.parent / "quartz157_build_cache_20261206"
TOOLCHAIN = Path(
    "/home/cosmosapjw/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
)
GO = ROOT / "src/games/go.rs"
OLD_SHA = "43fc6ad6a0823702ba9e6085b42a316a67c712b0bc90ca8f7f2cb4beb3ea66aa"
DIAG = RUN / "external157/diagnosis157/DIAGNOSE_GO19CN157.json"
INPUT = D / "GO_SNAPBACK_INPUT157.json"


def once(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, ("immutable Go repair artifact differs", str(path))
    else:
        write(path, value)


def make_input():
    diag = read(DIAG)
    assert (
        diag["status"] == "IMPLEMENTATION_VERIFIED"
        and diag["classification"] == "NATIVE_FALSE_SIMPLE_KO_SNAPBACK"
    )
    old = read(diag["original_receipt_path"])
    assert sha(diag["original_receipt_path"]) == diag["original_receipt_sha256"]
    value = {
        "schema": "origin157_go_snapback_input/v1",
        "diagnosis_sha256": sha(DIAG),
        "original_receipt_sha256": diag["original_receipt_sha256"],
        "native_go_before_sha256": OLD_SHA,
        "history": diag["history"],
        "native_before_board": old["final_native_state"]["metadata"]["board"],
        "native_before_hash": old["final_native_state"]["native_hash"],
        "gnu_after_board": diag["gnu_post_action_board"],
        "native_proposed_hash": diag["native_proposed_next_hash"],
        "expected_capture": [320, 339],
        "failed_native_action": 358,
        "lane": "go19_cn",
        "initial_options": {},
        "native_before_player": 1,
        "native_after_player": -1,
        "expected_repaired_ko_point": None,
        "original_false_ko_point": 358,
        "final76_results_unchanged": True,
    }
    once(INPUT, value)
    return value


def phase(name, attempt):
    make_input()
    dest = OUT / f"{name}_{attempt}"
    assert not dest.exists(), (
        "a completed/partial build prefix must be retained, not overwritten"
    )
    if name == "red":
        assert sha(GO) == OLD_SHA
    else:
        assert sha(GO) == read(OUT / "PATCH157.json")["after_sha256"]
    dest.mkdir(parents=True)
    shutil.copy2(SEED / "Cargo.toml", dest / "Cargo.toml")
    shutil.copy2(SEED / "Cargo.lock", dest / "Cargo.lock")
    shutil.copytree(SEED / "source_snapshot", dest / "source_snapshot")
    shutil.copy2(GO, dest / "source_snapshot/games/go.rs")
    shutil.copy2(D / "go157_fixture.rs", dest / "main.rs")
    shutil.copy2(INPUT, dest / "input.json")
    sources = {
        str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }
    write(
        dest / "SOURCES157.json",
        {
            "phase": name,
            "source_go_sha256": sha(GO),
            "files": sources,
            "fixture_source_sha256": sha(D / "go157_fixture.rs"),
            "checker_sha256": sha(__file__),
            "actual_production_go_copied_verbatim": True,
            "seed_fixture": str(SEED),
        },
    )
    env = {
        **os.environ,
        "CARGO_HOME": str(CACHE / "cargo_home"),
        "CARGO_TARGET_DIR": str(CACHE / "target"),
        "CARGO_NET_OFFLINE": "true",
        "CARGO_BUILD_JOBS": "2",
        "RUSTC": str(TOOLCHAIN / "rustc"),
        "RUSTDOC": str(TOOLCHAIN / "rustdoc"),
        "PATH": str(TOOLCHAIN) + ":" + os.environ.get("PATH", ""),
    }
    command = [
        str(TOOLCHAIN / "cargo"),
        "build",
        "--offline",
        "--locked",
        "--manifest-path",
        str(dest / "Cargo.toml"),
        "-j",
        "2",
    ]
    w0 = time.perf_counter_ns()
    with (
        (dest / "build.stdout").open("x") as out,
        (dest / "build.stderr").open("x") as err,
    ):
        built = subprocess.run(command, env=env, cwd=dest, stdout=out, stderr=err)
    write(
        dest / "BUILD157.json",
        {
            "command": command,
            "exit_code": built.returncode,
            "wall_ns": time.perf_counter_ns() - w0,
            "source_manifest_sha256": sha(dest / "SOURCES157.json"),
        },
    )
    assert built.returncode == 0, "compile failure is not a behavioral red result"
    binary = dest / "go_fixture157"
    shutil.copy2(CACHE / "target/debug/quartz_async_credit_fixture", binary)
    assert sha(binary) == sha(CACHE / "target/debug/quartz_async_credit_fixture")
    p = subprocess.run(
        [str(binary), str(dest / "input.json")], text=True, capture_output=True
    )
    (dest / "run.stdout").write_text(p.stdout)
    (dest / "run.stderr").write_text(p.stderr)
    result = json.loads(p.stdout.strip().splitlines()[-1])
    failed = {r["name"] for r in result["cases"] if not r["passed"]}
    expected = (
        {"observed_snapback_pure", "observed_snapback_in_place_undo"}
        if name == "red"
        else set()
    )
    assert failed == expected and p.returncode == (1 if name == "red" else 0), (
        p.returncode,
        failed,
    )
    result.update(
        phase=name,
        actual_binary_exit_code=p.returncode,
        binary_sha256=sha(binary),
        source_go_sha256=sha(dest / "source_snapshot/games/go.rs"),
        source_manifest_sha256=sha(dest / "SOURCES157.json"),
        input_sha256=sha(dest / "input.json"),
        checked_expected_behavior=True,
    )
    once(dest / "RESULT157.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


def patch(attempt):
    red_path = OUT / f"red_{attempt}/RESULT157.json"
    red = read(red_path)
    assert red["failed"] == 2 and red["actual_binary_exit_code"] == 1
    assert sha(GO) == OLD_SHA, "production Go changed before scoped patch"
    before = GO.read_text()
    after = before
    for owner in ("next", "self"):
        old = f"            if total_captured == 1 && placed_libs == 1 {{\n                {owner}.ko_point = single_cap;\n            }}"
        new = (
            f"            // A multi-stone snapback group must not create a ko ban.\n"
            f"            if total_captured == 1\n"
            f"                && placed_libs == 1\n"
            f"                && {owner}.neighbors(pos).all(|nb| {owner}.board[nb] != color)\n"
            f"            {{\n                {owner}.ko_point = single_cap;\n            }}"
        )
        assert after.count(old) == 1, (owner, "exact production branch not found")
        after = after.replace(old, new, 1)
    backup = OUT / "go_before157.rs"
    assert not backup.exists()
    backup.write_text(before)
    GO.write_text(after)
    (D / "GO_SNAPBACK157.patch").write_text(
        "".join(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                fromfile="a/src/games/go.rs",
                tofile="b/src/games/go.rs",
            )
        )
    )
    once(
        OUT / "PATCH157.json",
        {
            "schema": "origin157_go_patch/v1",
            "before_sha256": OLD_SHA,
            "after_sha256": sha(GO),
            "production_path": str(GO),
            "before_snapshot": str(backup),
            "patch_sha256": sha(D / "GO_SNAPBACK157.patch"),
            "red_result_path": str(red_path),
            "red_result_sha256": sha(red_path),
            "paths_changed": ["do_place", "apply_move_mut_internal"],
            "new_rule": "simple ko requires one captured stone, one liberty, and a singleton capturing group",
            "singleton_test": "no adjacent same-color stone; at most four comparisons, no additional group traversal",
            "primary_binary_rebuilt": False,
            "original76_results_changed": False,
        },
    )
    print("GO157_PATCH", sha(GO), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("red", "patch", "green"))
    parser.add_argument("--attempt", default="02", choices=("02",))
    args = parser.parse_args()
    if args.command == "patch":
        patch(args.attempt)
    else:
        phase(args.command, args.attempt)
