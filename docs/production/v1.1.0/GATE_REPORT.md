# v1.1.0 production gate report

Release candidate binary `mcts_demo` SHA-256 `e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819` (commit `024b3995`),
rustc 1.100.1, host RTX 3070 8 GiB, Ryzen 9 5900X. The gate specification is unchanged
(`docs/production/PRODUCTION_GATES_SPEC.json`, SHA-256 `88612c87…`, 51 clauses). The host was shared
with other jobs throughout (1-minute load average 17–34 on 24 threads); timing results carry that
load. Raw evidence: `evidence/` in the release bundle (paths below are relative to it).

The first candidate, `5cd79994…` (commit `1a41029b`), differs from the release candidate only in the
request layer: v1.1.0 accepts `setup_position: true` to skip the side-to-move parity check for
unreachable boards (API_CONTRACT.md). The search code is identical, and the three-way decision parity
below (published v1.0.1, `5cd79994`, `e02c7736`) gave 0 mismatches. Results marked (1st candidate) were
measured on `5cd79994` and carry over by that parity; unmarked results were measured on `e02c7736`.

## Method

v1.1.0 changes the request layer of the server only (parsing, validation, budget anchoring,
response fields). A clause is **re-run** when its evidence passes through changed code or the new
binary, and **carried over** with the reason stated when it does not. The bridge for carried-over
search evidence is decision parity: under the deterministic virtual clock, v1.1.0, the published
v1.0.1 binary and a rustc 1.100.1 rebuild of the v1.0.1 source returned identical `move`,
`chosen_idx`, `move_str`, `visit_probs`, `sims_total`, `blocks`, `root_value` and `error_code` on
1,279 requests per binary over the nine production lanes (history, explicit-virtual-clock and
board-plus-player request styles), 0 mismatches (`decision_parity_cpu_dev.json`). The Origin174 C04
VirtualClock matrix (`--server` against `--coevol166 parity_move`) also matched 117/117 with maximum
difference 0.0.

Inputs removed by the 2026-12-14 storage cleanup were substituted for the re-run
(`staging_README.txt`): the Origin168 chess held-out positions (replaced by the Origin169
`p0_chess_tsign` positions, same schema) and the pinned Origin165 legacy traces for gomoku7 and
go9_cn (regenerated with the published v1.0.1 binary; on the three lanes whose pinned traces
survive, regenerated and pinned traces agree on every compared field, `legacy_proxy_check.json`).

## Results

| Gate | Clause | Spec | v1.1.0 | Status |
|---|---|---|---|---|
| G_PROD_01 | Rust release unit-test failures | 0 | 938 tests, 0 failures; (1st candidate, 937 tests) 0 failures in 10 consecutive runs at load ≈17, one wall-clock test failed in each of two runs at load ≈30–34 | re-run, see note 1 |
| | Joseph-RLS PSD Cholesky error | ≤ 1e-12 | 3.33e-13 | re-run, pass |
| | PlasticCTM Frobenius clamp | ≤ 0.5001 | 0.5000 | re-run, pass |
| | observer cross-root isolation; GPU cache invalidation on weights digest | true | true; true | re-run, pass |
| G_PROD_02 | PlasticCTM µs/tick | ≤ 25 | 1.75 (gate run); 1st candidate 1.95, clean-build bench 2.61 at load ≈33 | re-run, pass |
| | observer PyTorch vs Rust max abs error | ≤ 1e-5 | 9.5e-7 | re-run, pass |
| | exact regret, tictactoe and othello6, prod − fixed | ≤ 0.002 | −0.0313; −0.0156 (1st candidate −0.0156; 0.0) | re-run, pass |
| | observer does not override controller | true | true | re-run, pass |
| G_PROD_03 | clean archive rebuild exit code; bit-identical | 0; true | 0; two clean builds of commit `024b3995` in different directories both `e02c7736…`, equal to the development build (commit `1a41029b` gave `5cd79994…` the same way); the release commit adds documentation only and changes no build input (`git diff --stat 024b3995 <release commit> -- src Cargo.toml Cargo.lock rust-toolchain.toml` is empty; the crate has no build script and embeds no build-time variable other than `CARGO_PKG_VERSION`) | re-run, pass |
| | portable AVX2/FMA dispatch; no target-cpu=native | true; true | true; true; 0 absolute host paths in the binary | re-run, pass |
| G_PROD_04 | chess codec 500 games; 9-lane perspective/odd-ply; key169 false hits | 0; 0; 0 | 0; 0; 0 | re-run, pass |
| | Tier-(1,12,48) CUDA graph max abs error | ≤ 1e-4 | 9.5e-7 | re-run, pass |
| | HardBudget 8 ms p95, max over 9 lanes (Origin174 C04 harness) | ≤ 8000 µs | at load ≈30–33: 10040 µs (chess); quiet-window re-run pending (watcher waits for 1- and 5-minute load < 16); 1st candidate at load ≈17: 7816 µs | OPEN: fails under load ≈30; quiet re-run pending (search time, see note 2) |
| | queries > 12 ms; block-0 overruns (C04 harness) | 0; 0 | at load ≈30–33: 3; 5; 1st candidate at load ≈17: 0; 0 | see the row above |
| | GPU peak VRAM | ≤ 4096 MiB | 1152 MiB reserved (1474 MiB device total in the 500 ms trace) | re-run, pass |
| G_PROD_05 | TT pool peak after 1,200 queries | ≤ 32 MiB | 31.97 MiB | re-run, pass |
| | steady-state RSS drift | ≤ 16 MiB | 4.63 MiB | re-run, pass |
| | rollback TT reuse-0 peak | 0 B | 0 B | re-run, pass |
| | legacy V5_eb 5 lanes, 60 records | 0 mismatches | 0 | re-run with two regenerated references, pass |
| | prod and baseline modes; malformed and Renju-fair rejection panics | true; 0 | true; 0 | re-run, pass |
| G_PROD_06 | all arena clauses | see spec | primary macro min 0.5971, lower-95 min 0.5642, per-lane failures 0, Rapfi 0.5680 / 0.5974 under opening clusters | carried over from v1.0.1 by decision parity; re-analysed (CORRECTIONS.md C2) |
| | BT-MLE Elo and CI lower bound | ≥ 0; ≥ −15 | league fit as published; direct suites 2+3: +102.2, opening-cluster 95 % [+73.4, +134.1] | carried over; re-analysed |
| | multigen I9, Gen2 non-degradation, causal interventions | true | as published | carried over (training artefacts unchanged) |
| G_PROD_07 | OpenSpiel Othello6/8, 8 external engines, Rapfi Renju 305 boards | 0 / 8 available / 0 | as published | carried over (rules and engine code unchanged) |
| | adversarial audit pytest | 14 passed, 0 skipped | 14 passed, 0 skipped | re-run, pass |
| G_PROD_08 | cargo test --release failures; passed | 0; ≥ 900 | as G_PROD_01 (938 tests) | re-run, see note 1 |
| | cargo test --features idea-foundry failures | 0 | 978 passed, 0 failed | re-run, pass |
| | pytest full suite failures | 0 | 1021 passed, 9 skipped, 0 failed | re-run, pass (see note 3) |
| | historical replay of 220 inputs | pass | as published | carried over (Python inference code unchanged) |
| | provenance skeleton files untouched | true | `git diff b66c0388 HEAD -- quartz_idea_foundry_skeleton.zip quartz_idea_foundry_skeleton.patch` is empty and both files exist (the Origin174 definition); v1.1.0 also leaves `docs/research/` and the gate specification unchanged | re-run, pass |

**Note 1 — wall-clock unit tests.** Two unit tests assert search results under a real 8 ms budget
on CPU (`quartz_prod_hard_budget_and_game_agnostic_tactical_shield`,
`budget_alloc_gpu_hard_budget_never_early_stops_on_connect4`). A load-matched A/B with the same
build profile gave 1 failure in 10 runs for the v1.0.1 source and 0 in 10 for v1.1.0
(`flaky_ab.log`). They are host-load sensitive, not a v1.1.0 regression.

**Note 2 — what the 8 ms figure measures, and the request scope.** The C04 clause is evaluated on
search-loop time, as in v1.0.1. Three further runs of `tools/release/latency110.py` (4 openings × up
to 12 plies × 9 lanes, ≈405 queries per scope and run) measured both budget scopes:

| Scope | Search p95 max | Server request p95 max | Client end-to-end p95 max | Client end-to-end max | > 12 ms | block-0 overruns |
|---|---|---|---|---|---|---|
| `search` (default) | 8.16 / 7.81 / 7.81 ms | 8.43 / 8.38 / 8.10 ms | 9.15 / 8.46 / 8.22 ms | 11.3 / 12.0 / 9.1 ms | 0 / 0 / 0 | 0 / 0 / 1 |
| `request` | 7.20 / 7.20 / 7.20 ms | 7.78 / 7.62 / 7.58 ms | 7.84 / 7.71 / 7.64 ms | 21.8 / 11.3 / 11.7 ms | 1 / 0 / 0 | 0 / 0 / 0 |

Under the default scope the extended runs exceed the 8 ms p95 in one of three runs (gomoku7, 8.16 ms)
and show one block-0 overrun. `budget_scope="request"` kept the server and client 95th percentiles
under 8 ms in all three runs; one run had a single 21.8 ms stall inside the search (othello8). The
tail is not bounded on this shared host; repeat on an idle host before relying on the 12 ms ceiling.

The table above was measured on the first candidate at load ≈17–30. On the release candidate one run
at load ≈30–33 (`latency110_e02c7736_load30.json`) gave, for the `search` scope, search p95 max 8.72 ms,
request p95 max 8.96 ms, client end-to-end p95 max 9.67 ms, end-to-end max 12.5 ms, one query over
12 ms and no block-0 overrun; for the `request` scope 9.02 / 9.26 / 10.92 ms, end-to-end max 13.2 ms, two
queries over 12 ms and four block-0 overruns. The C04 harness in the same window measured 10.04 ms
on chess. The search code is the first candidate's, so the difference is the host: at load ≈30 on
24 hardware threads the 8 ms budget does not hold. The gate therefore stays open until a re-run in a
quiet window (`quiet_rerun.sh`: 1- and 5-minute load averages below 16, load trace recorded beside
the results); its outcome is recorded in the G_PROD_04 row whichever way it goes.

**Note 3 — pytest.** The first full run (on the first candidate) failed 3 tests in
`tests/test_controller_regression.py`: their fixtures place four Black stones against none, a board no
game reaches, which v1.1.0 rejects as `invalid_board_state`. v1.1.0 adds the explicit opt-in
`setup_position: true` (parity check skipped, every other check kept) and the fixtures set it. On the
release candidate: 1021 passed, 9 skipped (absent JAX, an absent Origin173 binary, strict
controller-regression mode off), 0 failed, 260 s.

## Additional v1.1.0 checks

- API 1.1 contract tests (`tests/test_v110_contract.py`): 24 passed (23 on the first candidate; the
  24th covers `setup_position`).
- v1.0.1 JSON probe (`docs/production/origin174/probe_server.py`): rc 0, standard and
  space-before-colon variants answer the expected move.
- Audit probes (`audit_20261215/probe_inputs174.py`): 15/15 pass on v1.1.0 (the missing-player
  probe failed on v1.0.1).

## Commands

```bash
tools/release/clean_rebuild_check.sh <commit> <workdir> e02c77368e3260c054d512059ca977eff39a137b48fe51d11246dd5a2ee6d819
python tools/release/decision_parity.py out.json v101_published=<v1.0.1 bin> v101_src_rustc1100=<rebuild> v110=<bin>
QUARTZ174_BIN=<bin> QUARTZ174_RUN=<out> QUARTZ174_DOC_OUT=<out>/parity_doc.json Q173_RUN171=<models dir> \
  Q169_PREV=<prev168> Q173_PREV168=<prev168> Q173_RUN167=<run167> python tools/quartz174/parity.py
python tools/release/latency110.py out.json <bin> models/fit171_p0_s1711_alloc_spread.pt observers 4
python tools/release/reanalyze_arena174.py <c08_arena_a3 dir> out.json
cargo test --release --locked -- --test-threads=4 ; cargo test --release --locked --features idea-foundry -- --test-threads=4
pytest tests/test_adversarial_audit_20261213.py ; pytest tests/
```

## Post-release record: quiet-window re-run 1 (2026-12-15)

Appended after publication (tag `v1.1.0` → `d6273994`). The tag, the release assets and every row above
are unchanged.

The watcher `quiet_rerun.sh` (start condition: 1- and 5-minute load averages below 16) started run 1 at
15:13:47 KST at load 13.20 / 15.85 on the release binary `e02c7736`. During the 89 s run the 1-minute load
ranged from 13.2 to 21.6 (`evidence/quiet_rerun_1_load_trace.txt`). Raw results:
`evidence/quiet_rerun_1_c04_parity.json` and `evidence/quiet_rerun_1_latency110.json`.

| Clause or measurement | Result | Spec |
|---|---|---|
| hard_budget_8ms_all_9_lanes_p95_us_max (C04 harness) | 8117.6 µs, gomoku family (othello 7625, hex 7812, chess 7794, connect4 7107, tictactoe 4185) | ≤ 8000: fail |
| hard_budget_8ms_queries_gt_12ms_count | 0 | == 0: pass |
| hard_budget_8ms_block0_overruns | 4 (serial server go9_cn 2; arena harness gomoku15_omok 2) | == 0: fail |
| gpu_peak_vram_mib_max | 1152.0 MiB | ≤ 4096: pass |
| tier_1_12_48_cuda_graph_max_abs_err | 9.5e-7 | ≤ 1e-4: pass |
| VirtualClock parity | 117/117, max float difference 0 | |
| latency110, `search` scope (408 queries) | search p95 max 7.81 ms; request p95 max 9.04 ms; client end-to-end p95 max 9.19 ms (max 10.36 ms); no query over 12 ms; no block-0 overrun | descriptive |
| latency110, `request` scope (410 queries) | search p95 max 7.19 ms; request p95 max 8.32 ms; client end-to-end p95 max 8.45 ms (max 9.22 ms) | descriptive |

G_PROD_04 stays failed for v1.1.0: in a window that started below load 16 and rose to 21.6, the C04
serial 8 ms p95 missed the limit by 118 µs and four block-0 overruns occurred, against a limit of zero. The
separate two-scope latency harness kept the search p95 under 8 ms in both scopes, but its client end-to-end
p95 exceeded 8 ms in both. The watcher waits for a second quiet window; that result will be appended in the
same way.
