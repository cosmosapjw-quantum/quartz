# QUARTZ v1.1.0: install, verify, rebuild, run

## 1. Check the package

```bash
sha256sum -c SHA256SUMS
mkdir -p pkg && tar -xzf quartz-release.tar.gz -C pkg
(cd pkg && sha256sum -c CHECKSUMS.txt)
pkg/bin/mcts_demo --version     # mcts_demo 1.1.0 (quartz server api 1.1)
```

`pkg/bin/mcts_demo` has SHA-256 `e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819`.
The models and observers are the v1.0.1 files, byte for byte:
`models/fit174_gen2_s1941_mean.pt` (`a49e83e2…`), `models/fit171_p0_s1711_alloc_spread.pt`
(`724cf08d…`) and the seven `observers/obs_lofgo_no_<family>_plastic_ctm.bin`.

The binary needs Linux x86_64 with glibc; the observer kernels select AVX2/FMA at run time and
the build sets no `target-cpu=native`.

## 2. Rebuild the binary bit for bit

```bash
rustup toolchain install 1.100.1          # pinned in rust-toolchain.toml
mkdir -p pkg/src && tar -xf pkg/source/quartz-source.tar -C pkg/src
cd pkg/src && tools/release/build_release.sh
# prints target/release/mcts_demo and its SHA-256: e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819
```

`build_release.sh` checks that the pinned compiler is active, builds with `--locked`, and
remaps the source, target, `CARGO_HOME` and `RUSTUP_HOME` prefixes, so the result does not depend
on where these directories live. `tools/release/clean_rebuild_check.sh COMMIT WORKDIR` repeats
the gate check: two clean builds in different directories, an absolute-path scan of the binary
and the observer benchmark.

## 3. Python environment (GPU evaluator, tests, tools)

```bash
uv sync --frozen --extra dev      # Python 3.12, torch 2.11.0+cu128, as locked in uv.lock
```

## 4. Run the server

```bash
QUARTZ173_PROD=1 QUARTZ174_REQUIRE_EVALUATOR=1 pkg/bin/mcts_demo --server
```

Attach the evaluator and the observer per lane with `configure_prod` (unchanged from v1.0.1;
`docs/research/quartz_origin174/INSTALL_AND_RUNTIME.md`, section 3.1). The request fields,
defaults and error codes are in `API_CONTRACT.md`. Examples:

```json
{"cmd":"version"}
{"cmd":"move","game":"tictactoe","board":[1,1,0,-1,-1,0,0,1,0],"player":-1,"controller_mode":"quartz_prod","iters":16}
{"cmd":"move","game":"othello8","moves":[19,18],"controller_mode":"quartz_prod","budget_us":8000,"hard_budget":true}
{"cmd":"move","game":"chess","moves":["e2e4","e7e5"],"budget_us":8000,"budget_scope":"request"}
{"cmd":"move","game":"go9_cn","moves":[40,41],"player":1,"budget_us":8000}
```

## 5. Verify a working copy

```bash
QUARTZ_BIN=pkg/bin/mcts_demo uv run pytest -q tests/test_v110_contract.py   # API 1.1 contract, CPU only
python3 docs/production/origin174/probe_server.py pkg/bin/mcts_demo          # v1.0.1 JSON probe, still green
uv run python tools/release/decision_parity.py out.json ref=<v1.0.1 binary> new=pkg/bin/mcts_demo
cargo test --release --locked -- --test-threads=4                            # Rust unit tests
```

The GPU gates need the Origin166–171 research assets on the build host
(`tools/quartz174/parity.py` with `QUARTZ174_BIN`, `QUARTZ174_RUN`, `QUARTZ174_DOC_OUT`,
`Q173_RUN171`, and `tools/release/latency110.py`); GATE_REPORT.md records the exact commands.
