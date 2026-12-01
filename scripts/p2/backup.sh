#!/usr/bin/env bash
# Local backup of the P2 rebuild, verified after writing:
#   * incremental git bundle of the research branch (prerequisite: 65e7d3e9,
#     the foundry head on origin/agent/local-experiment-foundry);
#   * tarball of raw results (results_p2, .p2logs) incl. the EXIT1 checkpoint;
#   * the three release binaries used by the runs (main, M1, ext), environment freeze;
#   * SHA256SUMS over the backup directory.
# Nothing existing is modified or deleted.
set -euo pipefail
cd "$(dirname "$0")/../.."
BR=research/quartz-p2-native-20261201
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
B=$HOME/Dropbox/personal_projects/quartz_p2_native_backups/$(date +%Y%m%d_%H%M%S)
mkdir -p "$B"
git bundle create "$B/quartz_p2_native.bundle" "65e7d3e9..$BR"
git bundle verify "$B/quartz_p2_native.bundle" > "$B/bundle_verify.txt" 2>&1
tar -czf "$B/results_p2.tar.gz" results_p2 .p2logs
tar -tzf "$B/results_p2.tar.gz" > /dev/null
mkdir -p "$B/bin"
cp target/release/mcts_demo "$B/bin/mcts_demo.main"
[ -f target_m1/release/mcts_demo ] && cp target_m1/release/mcts_demo "$B/bin/mcts_demo.m1"
[ -f target_ext/release/mcts_demo ] && cp target_ext/release/mcts_demo "$B/bin/mcts_demo.ext"
gzip -9 "$B"/bin/*
uv pip freeze --python "$PY" > "$B/ENV_FREEZE.txt"
{
  echo "branch $BR"
  echo "local_head $(git rev-parse HEAD)"
  echo "remote_head $(git ls-remote origin refs/heads/$BR | cut -f1)"
  echo "created $(date -Iseconds)"
  sha256sum target/release/mcts_demo target_m1/release/mcts_demo target_ext/release/mcts_demo 2>/dev/null || true
} > "$B/PROVENANCE.txt"
(cd "$B" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
cat "$B/PROVENANCE.txt" "$B/bundle_verify.txt"
du -sh "$B"
echo "BACKUP_OK $B"
