# QUARTZ `v1.0.1-quartz-origin174` — Reproducible Build, Installation & Runtime Guide

## 1. Authoritative Build Flags & Bit-Identical Verification (`G_PROD_03`)

To reproduce the canonical `mcts_demo` binary (`SHA-256: d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`) bit-for-bit from a clean source archive (portable runtime AVX2/FMA dispatch, **zero** `-C target-cpu=native` flags):

```bash
SRC_DIR="$(pwd)"
CARGO_INCREMENTAL=0 \
CARGO_PROFILE_RELEASE_LTO=false \
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
RUSTFLAGS="--remap-path-prefix=${SRC_DIR}=/quartz_src" \
cargo build --release --bin mcts_demo

sha256sum target/release/mcts_demo
# Expected: d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b
```

Verify portable AVX2/FMA observer dispatch (`<= 25.0 us/tick`, measured `1.065 us/tick`):

```bash
./target/release/mcts_demo --coevol166 bench_observer 2000
```

## 2. Release Tarball Extraction & Integrity Check

```bash
sha256sum -c SHA256SUMS
tar -xzf quartz-release.tar.gz
```

Contents of `quartz-release.tar.gz` (license-clean QUARTZ-authored assets only; **zero** third-party GPL/proprietary engine binaries):
- `bin/mcts_demo` (`SHA-256: d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`)
- `source/quartz-source.tar` (exact `git archive` of immutable Release Candidate commit tagged `v1.0.1-quartz-origin174`)
- `models/fit174_gen2_s1941_mean.pt` (Gen2 `mean`-head primary QCN checkpoint, `SHA-256: a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca`)
- `models/fit171_p0_s1711_alloc_spread.pt` (Gen0 `Combo171` reference checkpoint, `SHA-256: 724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8`)
- `observers/obs_lofgo_no_<family>_plastic_ctm.bin` (7 LOFGO CPU `PlasticCTM` observers, 8,652 bytes each)
- `docs/` (release documentation, provenance reconciliation, known limitations, rollback instructions, `manifest.json`, `PRODUCTION_GATES_SPEC.json`)
- `CHECKSUMS.txt` (SHA-256 digests of every file inside the tarball)

## 3. Production Server JSON Protocol (`--server`, RFC 8259 Strict)

Start the unified production search server (enforcing strict evaluator attachment when `QUARTZ174_REQUIRE_EVALUATOR=1`):

```bash
QUARTZ173_PROD=1 QUARTZ174_REQUIRE_EVALUATOR=1 ./bin/mcts_demo --server
```

### 3.1 Attaching GPU Evaluator & CPU Observer (`configure_prod`)
Send one JSON line to `stdin`:
```json
{"cmd":"configure_prod","lane":"gomoku15_omok","gpu_spec":"bin_io_fast_unix:/tmp/eval.sock","evaluator_path":"models/fit174_gen2_s1941_mean.pt","observer_path":"observers/obs_lofgo_no_gomoku_plastic_ctm.bin","require_evaluator":true,"clear_cache":true}
```
- The server verifies the SHA-256 digest of `evaluator_path` against the live Unix-socket GPU worker's `hello` digest; any mismatch is immediately rejected with `error_code="configure_prod_failed"`.
- Without an attached evaluator, `require_evaluator=true` (or `QUARTZ174_REQUIRE_EVALUATOR=1`) rejects production moves with `error_code="evaluator_not_loaded"` instead of silently falling back to `ShortRollout`.

### 3.2 Supported 9-Lane Move Queries
All 9 lanes share the unified `coevol166::run_coevol_search_ex` production search engine (`tictactoe`, `othello6`, `othello8`, `gravity_connect4`, `hex5`, `chess`, `gomoku7`, `gomoku15` / `gomoku15_omok` / `gomoku15_free`, `go9` / `go9_cn`):

```json
{"cmd":"move","game":"tictactoe","board" : [1,1,0,-1,-1,0,0,0,0],"player":1,"controller_mode":"quartz_prod","iters":4}
{"cmd":"move","game":"othello8","moves":[19,18],"controller_mode":"quartz_prod","budget_us":8000,"hard_budget":true}
{"cmd":"move","game":"chess","moves":["e2e4","e7e5"],"controller_mode":"quartz_prod","budget_us":8000,"hard_budget":true}
{"cmd":"move","game":"go9","moves":[40,41],"controller_mode":"quartz_prod","budget_us":8000,"hard_budget":true}
```
- RFC 8259 whitespace around `:` and `,`, arbitrary key order, and typed duplicate-key / range / terminal / Renju+fair rejections are enforced uniformly.
- Available controller modes: `quartz_prod` (frozen production default), `quartz_voi_lc174` (verified exploratory lower-confidence VOI option), `fixed` (`FixedV5Eb` shared-engine control), and `baseline` (isolated rollback mode).

## 4. Reproducible Validation Commands

```bash
# 1. RFC 8259 JSON semantic probe (40/40, rc=0)
./venv/bin/python docs/production/origin174/probe_server.py ./bin/mcts_demo

# 2. Origin174 unit & integration suites
QUARTZ174_BIN=./bin/mcts_demo ./venv/bin/pytest -v tests/test_origin174_*.py

# 3. Adversarial game rules & Elo audit (14 passed, 0 skipped)
./venv/bin/pytest -v tests/test_adversarial_audit_20261213.py

# 4. Rust release & Idea Foundry tests (unset RAYON_NUM_THREADS)
unset RAYON_NUM_THREADS
cargo test --release -- --test-threads=4
cargo test --release --features idea-foundry -- --test-threads=4

# 5. Zero-trust raw-byte 51-clause verifier
./venv/bin/python tools/quartz174/verify.py <verify_manifest.json> <raw_dir>
```
