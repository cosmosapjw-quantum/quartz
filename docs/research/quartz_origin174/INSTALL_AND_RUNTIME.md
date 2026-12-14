# QUARTZ `v1.0.1-quartz-origin174` — Reproducible Build, Installation & Runtime Guide

## 1. Release Tarball Extraction & Integrity Check

From a clean directory containing `quartz-release.tar.gz` and `SHA256SUMS`:

```bash
sha256sum -c SHA256SUMS
mkdir -p pkg && tar -xzf quartz-release.tar.gz -C pkg
(cd pkg && sha256sum -c CHECKSUMS.txt)
```

Contents of `pkg/` (license-clean QUARTZ-authored assets only; **zero** third-party GPL/proprietary engine binaries):
- `pkg/bin/mcts_demo` (`SHA-256: d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`)
- `pkg/source/quartz-source.tar` (exact `git archive` of immutable Release Candidate commit tagged `v1.0.1-quartz-origin174`)
- `pkg/models/fit174_gen2_s1941_mean.pt` (Gen2 `mean`-head primary QCN checkpoint, `SHA-256: a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca`)
- `pkg/models/fit171_p0_s1711_alloc_spread.pt` (Gen0 `Combo171` reference checkpoint, `SHA-256: 724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8`)
- `pkg/observers/obs_lofgo_no_<family>_plastic_ctm.bin` (7 LOFGO CPU `PlasticCTM` observers, 8,652 bytes each)
- `pkg/docs/` (release documentation, provenance reconciliation, known limitations, rollback instructions, `manifest.json`, `PRODUCTION_GATES_SPEC.json`)
- `pkg/CHECKSUMS.txt` (SHA-256 digests of every file inside the tarball)

## 2. Authoritative Clean-Archive Rebuild & Bit-Identical Verification (`G_PROD_03`)

To reproduce the canonical `mcts_demo` binary (`SHA-256: d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`) bit-for-bit from `pkg/source/quartz-source.tar` (portable runtime AVX2/FMA dispatch, **zero** `-C target-cpu=native` flags):

```bash
mkdir -p pkg/src_build && tar -xf pkg/source/quartz-source.tar -C pkg/src_build
cd pkg/src_build

SRC_DIR="$(pwd)"
CARGO_INCREMENTAL=0 \
CARGO_PROFILE_RELEASE_LTO=false \
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
RUSTFLAGS="--remap-path-prefix=${SRC_DIR}=/quartz_src" \
cargo build --release --bin mcts_demo

sha256sum target/release/mcts_demo ../bin/mcts_demo
# Expected (both identical): d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b
```

Verify portable AVX2/FMA observer dispatch (`<= 25.0 us/tick`, measured `1.065 us/tick`):

```bash
../bin/mcts_demo --coevol166 bench_observer 2000
```

## 3. Production Server JSON Protocol (`--server`, RFC 8259 Strict)

From `pkg/`, start the unified production search server (enforcing strict evaluator attachment when `QUARTZ174_REQUIRE_EVALUATOR=1`):

```bash
QUARTZ173_PROD=1 QUARTZ174_REQUIRE_EVALUATOR=1 ./bin/mcts_demo --server
```

Send one newline-delimited JSON object per line to `stdin` starting with `{` (without leading whitespace before `{`).

### 3.1 Attaching GPU Evaluator & CPU Observer (`configure_prod`)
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
{"cmd":"move","game":"go9_cn","moves":[40,41],"controller_mode":"quartz_prod","budget_us":8000,"hard_budget":true}
```
- RFC 8259 whitespace around `:` and `,`, arbitrary key order, and typed duplicate-key / range / terminal / Renju+fair rejections are enforced uniformly.
- Available controller modes: `quartz_prod` (frozen production default), `quartz_voi_lc174` (verified exploratory lower-confidence VOI option), `fixed` (`FixedV5Eb` shared-engine control), and `baseline` (isolated rollback mode).

## 4. Reproducible Validation Commands (From `pkg/src_build`)

Run the following commands from `pkg/src_build` (after unpacking `quartz-release.tar.gz` to `pkg/` and `pkg/source/quartz-source.tar` to `pkg/src_build/`):

```bash
# 1. Portable RFC 8259 JSON semantic probe (stdlib Python 3 only, 40/40, rc=0)
python3 docs/production/origin174/probe_server.py ../bin/mcts_demo

# 2. Portable Origin174 unit & integration suites (requires Python environment with pytest, numpy, torch)
QUARTZ174_BIN="$(pwd)/../bin/mcts_demo" pytest -v \
  tests/test_origin174_server.py \
  tests/test_origin174_parity.py \
  tests/test_origin174_arena.py \
  tests/test_origin174_training.py \
  tests/test_origin174_release.py \
  tests/test_origin174_evidence.py

# 3. Rust release & Idea Foundry test suites (unset RAYON_NUM_THREADS)
unset RAYON_NUM_THREADS
cargo test --release -- --test-threads=4
cargo test --release --features idea-foundry -- --test-threads=4

# 4. Adversarial game-rules & Elo audit (14 passed, 0 skipped; expects target/release/mcts_demo from §2 build)
pytest -v tests/test_adversarial_audit_20261213.py

# 5. Zero-trust raw-byte 51-clause verifier (against a populated raw evidence directory)
python3 tools/quartz174/verify.py <verify_manifest.json> <raw_dir>
```

> **Note on Workstation-Only Suites**: `tests/test_origin174_dispatch.py` tests live Rapfi/external-oracle integration using local workstation asset paths (`EXT_RT` / `OLD166`) that are intentionally excluded from `quartz-release.tar.gz` for license cleanliness; run it only on a workstation with those external engines installed.
