# QUARTZ 1.2.0 production server

The Linux x86-64 server retains [API 1.1](../v1.1.0/API_CONTRACT.md). Both the command-line version and the server version reply now identify 1.2.0. The two supported GPU checkpoint families are Combo171 and Gen2-174. Keep their bundled LOFGO observers with them. New experimental training runs do not replace either model.

## Installation and rollback

Extract the archive in an empty directory. Verify the downloaded archive against SHA256SUMS first, then run the following from the extracted package.

```sh
sha256sum --check --quiet CHECKSUMS.txt
./bin/mcts_demo --version
printf '%s\n' '{"cmd":"version"}' '{"cmd":"move","game":"tictactoe","moves":[],"iters":16,"seed":7}' '{"cmd":"quit"}' | ./bin/mcts_demo --server
```

Install alongside the previous release. Stop routing new requests to the old process, let pending calls finish and send quit. Launch the new server with its matching evaluator. Check the version and evaluator digest before changing routes. To roll back, repeat with the verified 1.1.0 directory and its original assets. No persistent TT migration is required. Never mix servers or model workers across installations. The [previous installation guide](../v1.1.0/INSTALL.md) describes the GPU environment.

For a source rebuild extract source/quartz-source.tar into an empty directory and run tools/release/build_release.sh there with the pinned Rust toolchain and Cargo.lock. Compare the binary hash with the entry in CHECKSUMS.txt. The source tree includes the research tools. They have separate optional dependencies.

## Behavior and limits

Transposition-table lookups preserve per-bucket order. Cache invalidation discards search state and keeps cleared bucket storage for reuse. Send `{"cmd":"configure_prod","clear_cache":true,"clear_tt_pool":true}` to also return recycled buckets. The game implementations remain frozen. The controller is mathematical. CPU neural feedback supplies observations.

The default HardBudget scope remains search. For the opt-in client latency profile use `"budget_scope":"request","budget_us":8000,"budget_reserve_us":1250,"hard_budget":true` on a configured GPU move request. The default request reserve remains 600 microseconds. Larger reserves reduce available search work. Latency depends on host load, transfer and scheduling. The low-load p95 target does not guarantee a per-request deadline. Shared-load tails can exceed 8 ms. Strength under the request reserve remains unresolved. Direct noninferiority applies to the standard search scope only.

Keep diagnostic logging disabled when timing production calls. QUARTZ_V12_BLOCK_LOG requires a fresh file and QUARTZ_V12_RULES_PROBE is for isolated tests. The legacy GPU comparison omitted visit probabilities and cannot certify equivalence. The C14 Go failure is excluded from rewards. Only the spec-compliant implementation is shipped.

The release assets carry the gate report and its exact input identities. Experimental gains in training efficiency are unresolved. No per-game tuning, distillation or controller replacement is used.
