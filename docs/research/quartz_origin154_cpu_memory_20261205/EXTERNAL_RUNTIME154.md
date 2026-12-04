# Origin154 external runtime and validation scope

The campaign retains the frozen 76-cell panel: 19 route/lane configurations, two native colors, and `cpu_fresh154` / `cpu_gate154`. Both native arms use identical copied Origin153 R seed1535101 weights. These are historical completed48-update fits; their reuse gives no new Origin154 fit credit. `research154.frozen_model(lane)` is the model-path authority. The external adapter verifies the copied model, final fit hash, plan, teacher, initialization, lane, seed, arm, action dimension, and changed-weight condition.

The native nominal cap is16. The actual stopping request uses the lane calibration's `max(1000, round(median_fresh32_stop_cpu_ns *16/32))`, physical safety cap4096 and logical safety limit256. Native process CPU stopping, initialization/quantum overshoot and post-stop cleanup are distinct fields. Gate inference is charged to the Python parent and recorded as a nested diagnostic; it is not added again to whole-game parent CPU. Whole-game parent CPU plus child-process CPU includes the opponent and is not a matched native-only budget.

## Eight actual route implementations

| Route | Exact selected scope | Opponent control |
|---|---|---|
| Stockfish | Standard chess and Chess960, UCI typed legal moves |512 nodes, one thread,16MiB hash|
| GNU Go | Frozen Chinese/Japanese5/9/13/19 board configurations where configured in the panel |level1, fixed seed1527901, komi7.5; terminal score needs exact board parity|
| MoHex | Hex5 without swap |128-game/1-second ordinary UCT cap, one thread; two repaired configuration flags below|
| Rapfi search |9×9 Gomoku;15×15 Freestyle, Standard and Renju; rapfi15 lane |100ms, one thread, exact route rule code|
| Pons |7×6 gravity Connect4 |Actual solver with copied opening book;6-second per-query wall cap|
| OpenSpiel |TicTacToe exact minimax opponent; independent Connect4/Hex referee also reused |Actual in-process search, not a neural policy|
| NN7_X1 policy |7×7 Gomoku win4 |One frozen PyTorch policy inference; zero opponent tree-search credit|
| Rapfi NNUE policy |15×15 Freestyle |One frozen NNUE bridge inference; zero opponent tree-search credit|

Unsupported Korean Go, Omok and Caro rule equivalence remains blocked. Rapfi win5 does not substitute for native Gomoku7 win4. NN7 checkpoint variants and Rapfi ISA variants are asset variants, not independent engines. All15 named frozen inputs remain in the asset manifest, including the unselected model variants.

## MoHex repair and preserved failures

The Origin153 four SIGSEGV receipts remain unchanged and unscored. The repaired runtime uses the identical MoHex binary with `param_mohex perform_pre_search 0` and `param_mohex use_root_data 0`. The first removes the optional pre-search path implicated by the old logs. The second retains the original legal board rather than root fill-in data: disabling pre-search alone reached UCT but produced an invalid root move on both exact failed prefixes. Numeric0 is required by this build's GTP Boolean parser.

All three diagnostic attempts are preserved, including the literal-`false` parser rejection and the numeric pre-search-only invalid-move attempt. The initial diagnostic's mistaken planned/actual counter is explicitly corrected by a separate receipt; its raw bytes are unchanged. `MOHEX_REPAIR154.json` binds the failures, correction and selected successful two-prefix diagnostic. The successful run returned legal actions20 and16, ordinary UCT completion, and clean exits0. This is a verified configuration workaround for the frozen binary; the precise crashing source instruction was not established.

The snapshot contains all19 MoHex share files beside its copied executable. The two-prefix trace observed seven data-file types loaded from the copied runtime. No original project or asset directory is needed for those loaded data files.

## Copy/restore contract

`ASSET_BACKUP154.json` maps241 original source paths to230 unique byte objects (514245662 bytes). Original source paths and symlink targets are provenance. Snapshots and materialized runtime inputs are regular files, with no escaping symlinks. The runtime comprises35 mapped paths; the separate frozen-input copy comprises76 paths. Runtime files retain executable/data modes independently of read-only CAS object modes. The adapter searches with root-owned `frozen_models` and `frozen_provenance153` copies; the additional `frozen153` input copy preserves the original opening/fit source evidence.

After Git and CAS restoration, call `asset_snapshot154.materialize_runtime154(restored_run, manifest)` and launch a fresh interpreter:

```sh
DECLARED_PYTHON RESTORED_REPO/docs/research/quartz_origin154_cpu_memory_20261205/external154.py \
  --restore-probe --root RESTORED_REPO --run-dir RESTORED_RUN \
  --output-dir NEW_DIAGNOSTIC_DIRECTORY --ambient-python DECLARED_PYTHON
```

The equivalent callable is `external154.restore_probe(restored_repo, restored_run, output_dir=None, ambient_python=None)`. A fresh process is required if a different `pyspiel` extension has already been imported: the probe rejects an undeclared imported extension instead of replacing it silently.

The bounded probe performs seven single legal-reply checks plus the two exact MoHex prefix checks, totalling eight routes and nine actual engine decisions. Native operations are rule/opening replay only. It checks copied module identity, input hashes, legal action mapping, protocol exit status and ordinary MoHex UCT evidence. It reports zero games, zero new learning, and zero native searches. The first runtime preflight passed all eight routes; its raw receipt SHA is `533d2ed79a5e5d933ccd84e236c40564b8022f7f1f9a3ca9e10c00a58ec1acb1`.

The declared CPython3.12/Torch/NumPy environment and ordinary operating-system shared libraries remain ambient. This is a standalone project-code/data and engine-input restore contract, not a full operating-system or Python-environment snapshot. The restore probe reads copied Git helper/project code and RUN engine/model/data paths; original path strings remain documentary provenance only.

## Validation and game scoring

Final focused fixtures passed49 tests and8 subtests, including CPU threshold precedence/root-only stop, physical accounting, exact typed actions, gate/model identity, copied fit provenance, clean exit enforcement, and terminal WDL perspective. Two lanes × two native arms also completed four actual adapter preflight searches. Those calls are retained as implementation probes and excluded from scientific cost and strength aggregates.

A scored receipt requires a valid terminal/referee source or explicit opponent resignation, the frozen native color perspective, and clean native/opponent exits. GNU adjudication retains any disagreement with the raw native outcome. Constructor failures, unknown/failed exits, protocol/rule mismatches, Japanese cycle voids, wall caps and ply caps remain unscored. The raw receipt binds the source, native binary, plan, model and fit. Resume accepts an identical completed cell receipt only; partial attempts and failures are preserved rather than silently overwritten or retried.

Actual campaign completion, W/D/L and cost totals are established only by `SUMMARY.json`, `AUDIT154.json`, per-cell raw receipts and `CAMPAIGN_PROCESS154.json`. A finite panel with heterogeneous opponent budgets and reused openings does not establish general equal-compute strength.
