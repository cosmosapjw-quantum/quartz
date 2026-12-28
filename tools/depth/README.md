# Finite-time search in Quartz

This optional research harness uses the native single-thread Quartz tree, not a second game engine. It does not change default move selection. Each request starts a fresh tree. Linux thread CPU time and elapsed time cover encoding through teardown. Resources are scoped to the local decision service. Read LOCK.md and EXTENSION.md for the two protocols. The second was designed after observing one visit per broad Gomoku action. Do not pool it with the main comparison.

## Inspect or reproduce

At the root of a full Quartz checkout use the project virtual environment. For the recorded machine we used Python 3.12.13, NumPy 2.4.4 and PyTorch 2.11.0+cu128 on CPU, and Rust 1.100.1. Assertions must stay enabled.

```sh
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
P=venv/bin/python
D=tools/depth
A=$(mktemp -d)
export CARGO_TARGET_DIR="$A/target"
B="$CARGO_TARGET_DIR/release/mcts_demo"
(cd "$D" && sha256sum --check --quiet SHA256SUMS)
"$P" "$D/audit.py" "$D/evidence" > "$A/main.json"
cmp "$A/main.json" "$D/evidence/summary.json"
"$P" "$D/check_extension.py" "$D/evidence" "$D/sensitivity" > "$A/additional.json"
cmp "$A/additional.json" "$D/sensitivity/summary.json"
"$P" "$D/recover.py" "$D/evidence" "$A/recovered"
rustc --edition 2021 --test "$D/portable.rs" -o "$A/portable"
"$A/portable"
cargo test --release --locked --offline --features depth-study --bin mcts_demo depth_trial::
cargo build --release --locked --offline --features depth-study --bin mcts_demo
taskset -c 5 "$P" "$D/run.py" "$B" "$A/main"
taskset -c 5 "$P" "$D/extend.py" "$B" "$A/main" "$A/additional"
"$P" "$D/audit.py" "$A/main" > "$A/repeat.json"
"$P" "$D/check_extension.py" "$A/main" "$A/additional" > "$A/repeat-extra.json"
```

The first two reports need only the Python standard library. Float formatting can depend on the Python version. The offline Cargo commands require cached crates. Change the CPU index to an available dedicated logical CPU. The two drivers create fresh directories and will not replace previous measurements. Do not expect wall-clock games to be byte identical. Predictor table equality is sensitive to numerical kernels.

The locked binary was built with the search source from 69fbb95b, with training, resource criteria and driver fixed at 555c24a1. The extended runs use 4faa05b8. The timed binaries are identified by SHA-256 in their respective env.json. After measurement the selection routine was factored out into src/depth_allocation.rs and generalized to non-Copy handles. Use fixed.py with the pre-extraction executable, current executable and recovered directory to compare all non-timing receipts on fresh openings with 96 completed paths per decision. Test logs are scoped to this feature, not the complete repository. The original and extended timed receipts remain unchanged.

## What the records mean

Each gzip stream contains JSON lines. The file name identifies game, fitting seed and clock or treatment. The seed inside a game record generates openings. Each row records eight opening actions, the next player (+1), both policies, the deadline in nanoseconds, the final result and the first-timeout score (both in the first player's frame). Each trace includes the legal count, kept and visited counts, simulations, sum of squared visits, sum and maximum path lengths, paths of length at least three, added and played moves, position signature and nanosecond clocks. The later experiment also logs below-root omissions and ties for most visits. The engine continues after a timeout only for a separate terminal score. The Python verifier independently replays the rules, checks the paired design, all costs, clock flags, search identities and results. It does not prove internal values correct. The original records intentionally contain neither actions never played nor their hypothetical outcomes.

Use a fresh legal list ordered by a transported priority at every decision. The standalone Rust allocation module takes opaque handles and finite direct and corrected logits. It needs no coordinates, rule-specific rewards or names. Only materialize successors of retained handles. Keep chance, observation restrictions and utility conventions in the host game. Never apply a player's filter to a chance law. A pass is legal when the rules say so. Extra turns, private or simultaneous play and independent multiplayer rewards require suitable continuation algorithms. The supplied square features are only an adapter, and the two native games use alternating perfect-information rules. The correction is exactly a learned functional of second moments. Neither a universal strength gain nor discovery of the axes themselves was tested.

For the derivation and independent finite controls see the CLIPR_Net branch research/clipr-selective-depth-20261228, studies/depth. Reported cost ratios charge the full common fit to each player per 96 games. They are not claims of identical total simulation counts, infinite amortization, full engine process costs or GPU performance.
