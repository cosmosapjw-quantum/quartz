# A paid test of one more opponent response

This is an opt-in Quartz experiment. Normal search and the public default are unchanged. Read LOCK.md for the prospective comparison and GUARD.md for the later terminal control. Both use the actual native tree. Only the first opponent decision can gain a reply. No branch outside the admitted list receives a search visit at that node.

## What the evidence supports

Both primary scores against three levels of direct width four were 0.500 (96 games each). The additional screen was sometimes effective in the two-ply experiment, but forecast mean squared error exceeded that of a constant rate fitted to the corresponding model. Of 72 nominated Gomoku crossings, 26 left zero gain under full examination of replies to the same four moves. These included the largest warning, a position lost against an immediate reply after every legal move. In a separate test with terminal checks, the estimated player scored 0.4583 against direct with the same checks in both games. Neither comparison establishes superiority or equivalence. Keep all new behavior experimental.

## Verification

From the repository root with Python 3.12, NumPy and CPU PyTorch, one thread for each math library, assertions enabled, and a Rust toolchain with the locked dependencies installed, run

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
R=tools/reply
D=tools/depth/evidence
E=$R/evidence
G=$R/guard
(cd "$R" && sha256sum -c --quiet SHA256SUMS)
cargo test --locked --release --features depth-study --bin mcts_demo depth_trial::
python $R/test_analyze.py
python $R/analyze.py $D $E | cmp - $E/summary.json
python $R/check_guard.py $D $E $G | cmp - $G/summary.json
for task in shadow diagnose consequence
do
    python $R/$task.py $E | cmp - $E/$task.json
done
python $R/independent.py $D $E | cmp - $E/independent.json
```

The last test independently evaluates a fixed subset of 48 positions. It checks direct and corrected ranks and leaf values, with 16 recovered table hashes. The files preserve the values in opponent rank order. They cannot establish the identity of tied reply handles. The game verifier replays legal moves, outcomes, timing flags and score and cost aggregation. It does not reproduce wall times.

## Replicate on a new clock

Use separate empty output locations. The original release builds used 3fbf7263 for the main comparison and 024f97f2 for the supplementary runs. The latter contains both commands. Keep the same CPU affinity for both. CPU 5 was used here. On Linux with the standard Cargo target directory, run

```sh
cargo build --locked --release --features depth-study --bin mcts_demo
B=target/release/mcts_demo
A=$(mktemp -d)
python tools/depth/recover.py "$D" "$A/tables"
taskset -c 5 python "$R/run.py" "$B" "$A/tables" "$A/data"
taskset -c 5 python "$R/guard_run.py" "$B" "$A/tables" "$A/data" "$A/guard"
python "$R/analyze.py" "$D" "$A/data" > "$A/main.json"
python "$R/check_guard.py" "$D" "$A/data" "$A/guard" > "$A/extra.json"
```

For a cross-machine comparison remeasure the costs of the shared fit as well. This replication charges the archived common cost. Each JSON comparison shows full CPU and elapsed, timing through the first breach, uncorrected terminal results and deadline-adjudicated results. A first late request loses even if continuing would win. Neither program trains on these games.

## Scope

Ranks are computed by the existing learned view adapter. Scores and handles cross the choice boundary, with an optional game-supplied predicate for an immediate win. A new game needs a faithful legal-action and turn adapter, outcome semantics, calibrated score provider and fresh validation. The verified cases are deterministic alternating two-player public games with a signed terminal return and explicit forced passes where required. No general support for hidden information, stochastic turn order, multiplayer utilities or simultaneous actions follows from this experiment.
