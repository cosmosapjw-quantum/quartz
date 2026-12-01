#!/usr/bin/env bash
# Package raw evidence + summaries into docs/research/quartz_p2_native_20261201/evidence.
# Raw per-game JSONL is gzipped; summaries (computed in parallel, skipped when
# newer than their source), verdict, reports, counterfactuals, frontiers, logs,
# the EXIT1 checkpoint and checksums are copied as is.
set -eu
cd "$(dirname "$0")/../.."
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
D=docs/research/quartz_p2_native_20261201
E=$D/evidence
mkdir -p "$E"
JOBS=$(mktemp)
for sub in dev1 dev2 confirm transfer m1 ext exact exit heldout; do
  [ -d results_p2/$sub ] || continue
  mkdir -p "$E/$sub"
  for f in results_p2/$sub/*.jsonl; do
    [ -f "$f" ] || continue
    gzip -9 -c "$f" > "$E/$sub/$(basename "$f").gz"
    out="$E/$sub/$(basename "$f" .jsonl).summary.json"
    case "$sub" in exit) ;; *) { [ -s "$out" ] && [ "$out" -nt "$f" ]; } || echo "$f $out" >> "$JOBS" ;; esac
  done
  cp results_p2/$sub/*.manifest.json results_p2/$sub/*.log "$E/$sub/" 2>/dev/null || true
  for g in results_p2/$sub/*.txt results_p2/$sub/*.json; do
    [ -f "$g" ] || continue
    # VERDICT_primary.json in evidence/ is an annotated snapshot kept in docs
    case "$(basename "$g")" in VERDICT_primary.json) [ -e "$E/$sub/VERDICT_primary.json" ] && continue ;; esac
    cp "$g" "$E/$sub/"
  done
done
xargs -r -a "$JOBS" -P 6 -n 2 sh -c '"$0" scripts/p2/p2analyze.py "$1" > "$2"' "$PY"
rm -f "$JOBS"
[ -f results_p2/exit/exit1.pt ] && cp results_p2/exit/exit1.pt "$E/exit/exit1.pt"
cp results_p2/*.json results_p2/*.md results_p2/probe_models.jsonl "$E/" 2>/dev/null || true
python3 scripts/p2/integrity_check.py > "$E/integrity.json"
cp /tmp/cq/probe_hist.jsonl "$E/probe_history_nn7.jsonl" 2>/dev/null || true
mkdir -p "$E/logs"
cp .p2logs/*.log .p2logs/*.txt "$E/logs/" 2>/dev/null || true
$PY scripts/p2/build_ledger.py $D/MATHHARNESS_P2.json results_p2/dev1 results_p2/dev2 results_p2/confirm \
    results_p2/transfer results_p2/m1 results_p2/ext
uv pip freeze --python $PY > "$E/ENV_FREEZE.txt"
{ ~/.cargo/bin/rustc --version; ~/.cargo/bin/cargo --version; uname -a; } > "$E/TOOLCHAIN.txt"
sha256sum target/release/mcts_demo target_m1/release/mcts_demo target_ext/release/mcts_demo scripts/p2/bin/* \
    2>/dev/null > "$E/BINARIES_SHA256.txt" || true
(cd "$E" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
du -sh "$E"
