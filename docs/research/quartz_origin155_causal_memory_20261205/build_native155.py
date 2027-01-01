"""Scoped build/test runner; records failures and copies only a verified binary."""

from pathlib import Path
import sys, subprocess, json, shutil, hashlib, time

R = Path("/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205")
D = R / "docs/research/quartz_origin155_causal_memory_20261205"
RUN = R.parent / "quartz_origin155_causal_memory_run_20261205"
sys.path.insert(0, str(D))
from common155 import env


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


attempt = sys.argv[1]
out = RUN / "native155_verification" / attempt
out.mkdir(parents=True, exist_ok=False)
e = env()
e.update(CARGO_TARGET_DIR=str(RUN / "target"), CARGO_BUILD_JOBS="2")
commands = [
    [
        "rustfmt",
        "--edition",
        "2021",
        "--config",
        "skip_children=true",
        "src/mcts/memory155.rs",
    ],
    ["cargo", "test", "--release", "memory15", "--", "--nocapture"],
    ["cargo", "test", "--release", "state152", "--", "--nocapture"],
    ["cargo", "build", "--release", "--bin", "mcts_demo"],
]
results = []
print(
    "NATIVE155_BUILD_START",
    json.dumps(
        {"attempt": attempt, "free_bytes": shutil.disk_usage(R).free, "jobs": 2}
    ),
    flush=True,
)
for i, cmd in enumerate(commands):
    print("NATIVE155_COMMAND", json.dumps(cmd), flush=True)
    start = time.perf_counter()
    log = out / f"{i}.log"
    sources = {
        n: digest(R / "src/mcts" / n)
        for n in ["memory155.rs", "memory153.rs", "memory154.rs", "state152.rs"]
    }
    with log.open("w") as f:
        p = subprocess.run(cmd, cwd=R, env=e, stdout=f, stderr=subprocess.STDOUT)
    row = {
        "command": cmd,
        "exit_code": p.returncode,
        "wall_s": time.perf_counter() - start,
        "log": str(log),
        "log_sha256": digest(log),
        "source_sha256_before_command": sources,
    }
    results.append(row)
    save(out / "commands.json", results)
    print("NATIVE155_COMMAND_END", json.dumps(row), flush=True)
    if i == 0 or p.returncode:
        snap = out / f"sources_after_command{i}"
        snap.mkdir(exist_ok=True)
        for n in ["memory155.rs", "memory153.rs", "state152.rs"]:
            shutil.copyfile(R / "src/mcts" / n, snap / n)
    if p.returncode:
        print(log.read_text()[-18000:], flush=True)
        sys.exit(p.returncode)
b = RUN / "target/release/mcts_demo"
dest = RUN / "mcts_demo155"
shutil.copy2(b, dest)
assert digest(b) == digest(dest)
receipt = {
    "schema": "origin155_native_verification/v1",
    "status": "focused_native_tests_and_release_build_completed",
    "commands": results,
    "binary": str(dest),
    "binary_sha256": digest(dest),
    "source_sha256": {
        n: digest(R / "src/mcts" / n)
        for n in ["memory155.rs", "memory153.rs", "memory154.rs", "state152.rs"]
    },
    "target": str(RUN / "target"),
    "disk_free_bytes": shutil.disk_usage(R).free,
    "scientific_games": 0,
    "scientific_fits": 0,
    "broader_ci_status": "not asserted",
    "attempts": [
        {"path": str(p), "sha256": digest(p), "commands": json.loads(p.read_text())}
        for p in sorted((RUN / "native155_verification").glob("attempt*/commands.json"))
    ],
}
assert (
    receipt["source_sha256"]["memory154.rs"]
    == "3f9876e7a04b884be31629117a9bdb057ed0ce355ffbb46188c8ec87ea2fab7f"
)
save(D / "NATIVE_VERIFICATION155.json", receipt)
print(
    "NATIVE155_BUILT",
    json.dumps({k: v for k, v in receipt.items() if k not in ["commands", "attempts"]}),
    flush=True,
)
