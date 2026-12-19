#!/usr/bin/env bash
set -u
h=${PWD}_run/attempt-1/C06/raw
for mode in release foundry; do
    args=()
    if [[ $mode == foundry ]]; then args+=(--features idea-foundry); fi
    git research cargo test --release --locked -j 3 --offline "${args[@]}" -- --test-threads=4 > "$h/$mode.log" 2>&1
    rc=$?
    echo "$rc" > "$h/$mode.exit"
    tail -6 "$h/$mode.log"
done
