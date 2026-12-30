#!/usr/bin/env bash
# Isolated incremental build. No official workflow or launch fallback.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
case "$#" in
  1) case "$1" in cpu|gpu) ;; *) echo 'Usage: dev_check.sh cpu|gpu' >&2; exit 2 ;; esac ;;
  *) echo 'Usage: dev_check.sh cpu|gpu' >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out="$HOME/quantum/research/quartz_v13_dev_run_20261230"
export CARGO_TARGET_DIR="$out/build"
[[ "$(realpath -m "$CARGO_TARGET_DIR")" == "$CARGO_TARGET_DIR" ]]
mkdir -p "$out"
cargo build --offline --locked --release --bin mcts_demo -j 3
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_dev_replay.py
./venv/bin/python -B - "$1" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

def run(built):
    cmd = [sys.executable, "-B", "-m", "tools.v13.dev_replay", sys.argv[1]]
    if built:
        cmd.append("--built")
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
    print(proc.stdout, flush=True)
    proc.check_returncode()
    path = Path(proc.stdout.splitlines()[0]) / "dev_summary.json"
    record = json.loads(path.read_text())
    if record["status"] != "DIAGNOSTIC_ONLY" or record["build"] != ("local" if built else "rc"):
        raise RuntimeError("unexpected record")
    return record

ref, local = run(False), run(True)
if ref["virtual_inputs_sha256"] != local["virtual_inputs_sha256"]:
    raise SystemExit("Different virtual inputs. Inspect the raw logs.")
if ref["virtual_decisions_sha256"] != local["virtual_decisions_sha256"]:
    raise SystemExit("Behavior changed. Inspect the two virtual traces before proceeding.")
print("Same virtual inputs and decision fingerprints. Development only.")
PY
