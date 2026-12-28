# Conditional admission using only observable ranks

This opt-in experiment uses Quartz 0963727a8d1d4b0b64c644f2b0e6bd94b5b229ff as its Rust base. The native engine and the established direct policy remain unchanged. Read LOCK.md for the fixed protocol and ../reply/LOCK.md for timing definitions and limits. The original calibration data remain under ../reply/evidence. This experiment uses only the calibration rows for learning. The cost ledger includes the earlier full fit and calibration. The runner enumerates the effects of whole admission policies, not isolated outcomes.

## Reading the evidence

Each three-bit observation comprises a root-rank flag, a normalized gap test and a candidate-rank change flag. A set bit in the mask adds the proposed reply. A coarse state marks a request if either of the two fine bits is set. The compiled gate fields in *-gate.json encode these decisions as constants for the native interface. They do not represent observations, sample sizes, fitted probabilities or credible intervals. The independent checker reconstructs every comparison and the active bits, verifies all paired game traces and certifies only finite optimality over this policy class. A test address and any unplayed outcome are unavailable to the decision. The older coupled-label test and the new optimization can select different policies even with the same initial information.

At 7 ms against direct search the coupled policy scored 42/96 on Gomoku and 41.5/96 on Othello. The earlier and current gate both saw the same new positions for the shallow comparison, with 1532 vs 802 and 1730 vs 1587 added edges. A reduction in additions is not evidence of an accuracy or playing advantage. No default changes.

## Commands

From the Quartz checkout, run in a clean destination using the project environment, one pinned core and unlocked clock counters. A new timed run will give different visit counts. All replay checks below refer to archived rows.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
V=./venv/bin/python
R=tools/reply
D=tools/depth/evidence
X=tools/access
E=$X/evidence
(cd "$X" && sha256sum -c --quiet SHA256SUMS)
"$V" $X/check.py $D $R/evidence $R/guard $R/joint $E | cmp - $E/summary.json
"$V" $R/independent.py $D $E | cmp - $E/independent.json
cargo test --offline --locked --release --features depth-study --bin mcts_demo depth_trial::
cargo build --offline --locked --release --features depth-study --bin mcts_demo
A=$(mktemp -d)
"$V" tools/depth/recover.py "$D" "$A/tables"
taskset -c 5 "$V" $X/run.py target/release/mcts_demo "$A/tables" $R/evidence "$A/arena"
"$V" $X/check.py $D $R/evidence $R/guard $R/joint "$A/arena" >"$A/summary.json"
```

Python assertions must be enabled. The reference clock used Linux, logical CPU 5 on the same workstation, and the archived generation and training charges for the shared evaluator. Re-estimate these for another host. The engine applies no map-dependent choices in this allocation routine. The underlying board representation, leaf evaluator, rules and outcome still need an adapter for each new game.
