# Origin90 compact native implementation

## Result and contract

Opt-in `compact90: true` requires a valid native GEOM request (history-aware origin76, prefix87, seed101/41/211). Default audit response shape remains unchanged. The frozen GEOM arithmetic and coefficients are unchanged.

Accepted native decisions no longer construct prefix snapshot JSON. Full snapshots remain for numerical fallback and stage4 Python callbacks. Compact final responses omit `partial` and `allocation65`, retain scalar fields, votes, full cache keys/hit indices/counts and all `geom89.decisions`, and add `compact90: true`. Compact `prefix87.trace` contains fallback snapshots only. Compact `prefix87.paths` is the final exact search path list. `prefix87.chosen` remains the selected move.

Proof roots retain move/kind/proof/cost fields, omit partial payload, carry compact90:true, and have no prefix87/geom89 fields as before. A CERTIFICATE response can gain two bytes from the explicit marker; total payload reduction is assessed over actual games by the parent experiment.

The source patch changes output construction only. Proof computation, tree expansion, evaluator requests, exact cache, selection and stopping arithmetic are untouched. The full-mode differential checks compare semantic JSON excluding only whole_ns/proof_ns/wall_ns at all nesting levels.

## Identity

- Final binary: /home/cosmosapjw/quantum/research/quartz_origin90_occupancy_run_20261130/mcts_demo
- Binary SHA256: c703940728ad620ca6d94d4b7df1b5e7abda3c1540297c5c70590a9cb1e89372
- k47_nn.rs SHA256: 000b097394a18ce9fbcd1c2d2d0deb18447081a511dd823e4c40cbbe8b47703c
- geom89.rs unchanged SHA256: 426f96b9744015bd1d013c5d9bfcaa90704198022ce9cf1a360afe5c73ab17fd
- geom89_coeff.rs unchanged SHA256: 136bf60036c3c7ae59273baf98baa9e643c0540f1fb8ce7bff00bfad65a12b43
- Original source SHA256: dfcaa5d2f90b55eb90f52d922fd0967413c1f4e914a884ef9987b2c8136b7a60

## Commands and observed results

Working directory: /home/cosmosapjw/quantum/research/quartz_origin77_context_20261129.

1. `python3 docs/research/quartz_origin90_occupancy_20261130/native90/protocol90.py --binary /home/cosmosapjw/quantum/research/quartz_origin89_native_run_20261130/mcts_demo --red`
   Expected failure exit1, unknown compact90 field. PROTOCOL_RED90.log captures actual failure before source modification.
2. `CARGO_TARGET_DIR=/home/cosmosapjw/quantum/research/quartz_origin84_kg_run_20261129/cargo cargo build --release --offline --bin mcts_demo -j6`
   Final build exit0,72s,121 warnings. BUILD90.log.
3. `python3 docs/research/quartz_origin90_occupancy_20261130/native90/protocol90.py`
   Exit0. Six synthetic protocol cases: uniform fallback, continued uniform reaching0/1/2/4, sparse fallback, nonuniform native, CERTIFICATE, PARTIAL47. Four invalid request combinations rejected before evaluator use. Exact old89/new full scientific receipts and evaluator/callback transcripts; compact projected receipt/path equality. PROTOCOL_GREEN90.log.
4. `CARGO_TARGET_DIR=/home/cosmosapjw/quantum/research/quartz_origin84_kg_run_20261129/cargo cargo test --release --offline --bin mcts_demo -j6`
   Exit0. 678 passed,0 failed,89 ignored,0 filtered. TEST90.log. This is the binary unit-test suite; ignored tests remain unexecuted.
5. `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /tmp/wssg_p2_full_20261120/venv/bin/python docs/research/quartz_origin90_occupancy_20261130/native90/profile90.py`
   Recording executed12 actual seed101 NN calls for8 matched roots; parity assertions passed. Full heaptrack run exited0. Initial orchestration stopped because the installed profiler uses .zst rather than .gz. PROFILE90.log preserves this failure. Extension handling was corrected; completed traces and neural transcripts were reused.
6. `heaptrack --record-only -o /home/cosmosapjw/quantum/research/quartz_origin90_occupancy_run_20261130/HEAP90_compact /home/cosmosapjw/quantum/research/quartz_origin90_occupancy_run_20261130/mcts_demo --server`, stdin from HEAP90_compact.input.jsonl.
   Exit0. `heaptrack_print -f <trace.zst> -n 5` exited0 for each mode.
7. `python3 docs/research/quartz_origin90_occupancy_20261130/native90/summarize_profile90.py`
   Exit0. Validated repeated transcript blocks and exact full/compact input identity after removing compact90. HEAP90.json and PROFILE_SUMMARY90.log preserve counts/hashes.

A first full-response test compared nested proof timing fields and failed only on measured nanoseconds; comparator corrected to exclude the same documented timing fields recursively (PROTOCOL_FIRST90.log). The added final-path contract was first tested against the earlier compact binary and failed on missing paths (PATH_RED90.log), then added and rebuilt. Initial directory/path editing-script failures occurred before production writes and are not counted as scientific tests.

## Whole-process allocation measurement

Six retained CAP roots plus CERTIFICATE/PARTIAL47 roots, seed101;100 repetitions of each8-root sequence. The two Rust processes each replayed800 roots using prerecorded real NN outputs. Only the12 original evaluator calls are new NN inference. Heaptrack covers Rust proof, tree, cache and JSON protocol/output, including process startup; it excludes the external Torch process.

| Observable | Full audit | Compact |
|---|---:|---:|
| Allocation calls |602612|301313|
| Temporary allocations (heaptrack_print)|21795|16896|
| Peak heap (profiler text)|189.18K|151.18K|

Whole-process allocation calls decreased by approximately50.00% on this fixed batch. This is an allocation measurement, not a live-game wall-clock claim. The retained .zst traces and compressed exact input streams permit replay. Engine source and final binary match the identities above.

## Scope and handoff

The parent performs fresh actual-NN full-game parity and deployment CPU/wire analysis. This lane supplies the complete runnable compact feature, default-mode regression, synthetic fallback/stage4/proof boundaries, binary test suite and whole-Rust-process allocation sample. No git staging, commit, push, branch change or backup deletion was performed by this worker.

Skill context: PhysMath Research Loop1.3.0 POLICY_INTEGRATION, R2/C2/C5/C6 contracts; Superpowers writing-plans and test-driven-development. One bounded implementation/verification episode; no recursive review.
