#!/usr/bin/env bash
# Timed measurements of Origin159 that need a quiet machine, run strictly one after another
# once no evaluation or game worker of this origin remains: head panels (C05), kernel and
# width paired timing (C08, C07), regime-typed CPU panel (C08).
# Other users' or sessions' processes are never stopped. After this origin's workers end,
# the block waits up to 20 minutes for the 1-minute load average to fall below 6, then
# proceeds either way; the load at each step is logged and every timing design is paired
# and interleaved, so slowly varying background load affects all arms of a comparison alike.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CPU_PY=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python
GPU_PY=/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python
while pgrep -f "evaluate159.py|games159.py|train159.py|research159.py" > /dev/null; do sleep 30; done
for i in $(seq 1 40); do
  awk '{exit !($1 < 6)}' /proc/loadavg && break
  sleep 30
done
cd "$HERE"
step() { echo "QUIET159 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) start $*"; "$@" || { echo "QUIET159_FAILED $*"; exit 1; }; }
step "$GPU_PY" -B head159.py budgets
step "$GPU_PY" -B head159.py fixed
step "$GPU_PY" -B head159.py cpu
step "$GPU_PY" -B head159.py analyze
step "$CPU_PY" -B timing159.py kernel
step "$CPU_PY" -B timing159.py width
step "$CPU_PY" -B regime159.py
echo "QUIET159_DONE $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
