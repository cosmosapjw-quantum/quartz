# Quartz Origin168 — switch value and capsule contrast

2026-12-12 KST. **HOLD**. Research only. The Origin167 production gates 02/04/05/06 remain unverified. No changes to defaults, P2, prior failure judgments or the production branch.

## What the pilot supports

Run one shared game configuration and let the mathematical controller choose. CPU PlasticCTM provides measurements. Use `signed_switch` as an opt-in data source for follow-up, pending replication. In the balanced pilot it produced better value labels by the downstream loss criterion, worse policy targets and a weak arena score. Do not equate these endpoints. H3 in the original registration used the earlier `event` controller.

| Registered test | Observations | Decision |
|---|---|---|
| H1, centered Gram defect below 1e-4 | Worst 2.655e-6 across 6 reflected models × 1710 nondegenerate held-out boards | met within sample |
| H2, effective rank ≥6 and B32 N225 median below 1.8 ms | 1.482–1.710 ms per warmed forward median. All 10260 rank measurements below 6 | failed |
| H3, reflected event-source value MSE below fixed | 0.899807 vs 0.765574. When both arms also have training value labels, 0.864483 vs 0.770283 | failed |
| H4, old q-specific signed forecast beats zero | Capped MSE 0.0597432 vs 0.0601852. Natural-terminal MSE difference bounded by [−0.000950, 0.000179] | capped point estimate only |

The pooled mean gives 0.0599951 and the raw query mean 0.0597415. The historical shrinkage correction has no demonstrated advantage. A stratified resample of 24 roots per lane, keeping all four consecutive blocks together, yields descriptive 95% quantiles [−0.001016, 0.000107] for capped MSE difference vs zero. Roots can revisit equivalent boards. H4 evaluates a group predictor. Calibration of the live neural observer remains unresolved.

## Learning follow-up after independent review

For each source collect 8 games on each of nine lanes. The first experiment used fixed-only evaluation games. The fresh follow-up used 8 new games per lane for **each** evaluation source and matched their per-lane counts and natural-terminal labels. Remove evaluation observations sharing player, planes and legal moves with any training observation from either source on that lane. No labels copied between different boards. Match the number of training policy and value targets in each arm. States, generation costs and label difficulty can still differ. Reduce within lane, then equally within each family, then equally across represented families, then average three training seeds.

| Follow-up source | Value MSE, 5 families | Without Connect Four, 4 | Policy CE, 7 | Mean fit seconds |
|---|---:|---:|---:|---:|
| fixed | 0.879891 | 0.686426 | 2.642261 | 5.16 |
| signed_switch | 0.740129 | 0.664734 | 2.726330 | 3.46 |
| fixed visits + signed terminal outcomes | 0.765507 | 0.689586 | 2.650562 | 6.74 |

Each follow-up run uses 2433 policy and 1443 value observations per epoch. Evaluation uses 2550 observations, 1780 with matched natural outcomes. Chess and Go9 lack matched terminal support. Signed value MSE was lower for all three initializations. Connect Four accounts for 87.58% of the mean drop. The drop excluding that family is 0.02169. The split variant uses two forwards per optimizer step on its own two batches, then one backward pass. It recovers some policy accuracy but loses the value advantage outside Connect Four. All three share evaluation data. This is exploratory reuse. Three initializations use one data panel, so they do not supply three independent estimates of data-generation uncertainty. CE measures prediction of mixed search visits. No external teacher or paired student is involved.

Total 12 registered fits + 6 balanced fits + 3 split fits. RTX 3070, Python 3.12.3, PyTorch 2.11.0+cu128. FP32, 128100 parameters including unused heads, single-layer Transformer, 16 capsules of dimension 64, direct local readout, local SE. Quick-CapsNet-inspired reduction is a Quartz adaptation. Shared architecture and hyperparameters, with explicit rule, board and family metadata. No unseen-game transfer claim. The main 12 fits peaked at 314 MiB reserved by PyTorch. Measured fits exclude generation and validation. Timing order, warmup and system load can influence costs. Data were generated on the CPU search path, while arena search used the GPU checkpoint.

## Why geometry alone failed

With C the squashed capsules, X their centered version and μ the Transformer mean, the reflected output is X R + 1 μᵀ, R a Householder matrix oriented along μ, identity at zero. See [LAB.md](LAB.md) R04–R06. The mean is μ. At fixed weights both the value and local SE heads read only μ. Action cross-attention is the direct route by which a contrast change can matter. Gradients during training can also differ.

Frozen seed 168 event model, reflection versus ordinary attention, maximum absolute value difference 1.19e−7, mean policy total variation 0.000375. Replacing all capsules by their mean gives TV 0.000043. Removing local action coordinates lowered mean CE on both reflected source arms in the primary experiment. The ablation removes addressability, so this can reflect near-uniform targets.

For an exploratory redistribution let G = XXᵀ and t = tr G > 0. Apply X ← (I − G/(3t))X then restore its Frobenius norm. For normalized squared singular values p, the unnormalized map is f(p) = p(1−p/3)². Its derivative (1−p/3)(1−p) is nonnegative on [0,1]. The ratios f(p)/p decrease, so after normalization every sorted leading partial sum is no larger. Entropy cannot decrease, and a zero singular value stays zero. The implementation handles zero by returning zero centered contrast. Four steps raised effective rank 1.249 → 2.293 with policy TV 0.000024 and unchanged mean within FP32 tolerance. No training or strength credit for this intervention. The next proposed readout is a second centered moment with a zero-initialized projection into the value head, evaluated against the mean-only control.

## Search, drift and heterogeneity

The initial 15f3a198 README emphasized adaptive root risk with no per-game tuning. af2f4c19 and 79ed984b are historical Gomoku7 evidence. 1a5b0e64 corrected the input contract. Base c9fadfadb88a080381729d6c2e740eb244c4a164. The Rust controller retains the actual EB decision, minimum-block rule and drift fallback. It uses the learned unconditional gain clipped to ±2 times predicted switch probability, less price per ms times measured or predicted block cost. Deeper CPU rollouts (q2) do not calibrate incremental GPU requests. A shared event gate can still send a fast block without observer intervention. Fixed constants and model settings remain. No per-game tuning or Optuna.

In eight external runtimes across 19 engine/rule cells there were 37 legal or rule checks and one GNU Go resignation. Othello/OpenSpiel checks rules. The other diagnostics compare a frozen reference to external engines. See [external.json](external.json). Separate learner and live GPU search cover TicTacToe, Othello6/8, gravity Connect Four, Hex5, chess, Gomoku7, Omok15 and Go9 CN. Explicit pass alternation is required for child-to-parent return signs. Neither the inherited exact_oracle field nor a capped zero constitutes a solved outcome.

The nine GPU arenas paired colors on two openings each with a shared first reflected event checkpoint. 11 wins, 18 losses, 0 terminal draws, 7 censored (3 chess and 4 Go). The inherited draws field includes the capped games. Wall per choice 46.25 vs 47.16 ms exceeds nominal 8 ms, with 95.08% and 94.93% spent waiting on the GPU pipe including serialization, model computation and transport. Warm tensor forward and end-to-end wall are different measurements. Cache identity includes the board hash and thresholded planes. Exact parity for all model inputs including ply and legal order has not been established. Treat the arena as path validation only.

## Mutation ledger and next decision

Old 3520 blocks, 178 switches. New 864 blocks, 44 switches including 6 unidentified continuations. H4 fit uses old records only. Old and new cost-gain updates move q0/q1/q2 research weights from uniform through 0.35029/0.32750/0.32221 to 0.35565/0.33250/0.31185. The separate even-root fork changed odd-root replay counts from 90/90/90 to 96/90/84. See [weights.json](weights.json).

1271 inherited records and 20 Origin166 candidates each have a pointer and mutation proposal. Eight shared derivative probes crossed with three query types ran on an additional 576 roots with 2304 blocks, 123 switches, nine censored. These probes borrow ideas such as age, support and previous switches. Their labels identify the ancestral operator. Each probe tests one derived feature. The first-vs-later block probe had the lowest observed difference vs zero (−0.000474) but terminal bounds [−0.001297, 0.000233] cross zero. There is no individual requalification. See [replay.json](replay.json). [result.json](result.json) separates proposal probabilities for CE and MSE, proportional to exp((fixed−arm)/(fixed+arm)). The follow-up probabilities are for planning a new panel only.

Next run should compare persistent batched inference with exact full-input cache keys against the present pipe on identical positions. Measure online end-to-end latency and policy/value parity, then run independent data panels with leave-one-family-out reporting, paid continuation for censored branches and equal wall budgets. Keep the baseline if benefits vanish on exclusion of one family. Do not promote from this pilot.

## Reproduction

Use the repository root. The standard-library first command checks the bundled observations and reproduces four derived files byte for byte. Use a fresh output directory for a complete rerun on a disposable worktree. The scripts write summaries next to their source. The external adapters additionally require the original installed engine suite and frozen Origin159/166 roots and weights. Full reruns are stochastic and wall dependent.

```bash
z=docs/research/quartz_origin168_switch_20261212
venv/bin/python -B "$z/verify168.py"
export Q168_RUN="${PWD}_run"
export CARGO_TARGET_DIR="$Q168_RUN/target" CARGO_BUILD_JOBS=5
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
mkdir -p "$Q168_RUN"
cargo build --offline --locked --release
cargo test --offline --locked --release > "$Q168_RUN/tests.log" 2>&1
venv/bin/python -B "$z/generate168.py"
venv/bin/python -B "$z/harness168.py"
venv/bin/python -B "$z/model168.py"
venv/bin/python -B "$z/arena168.py"
venv/bin/python -B "$z/paired168.py"
venv/bin/python -B "$z/probe168.py"
venv/bin/python -B "$z/replay168.py"
venv/bin/python -B "$z/split168.py"
venv/bin/python -B "$z/close168.py"
venv/bin/python -B "$z/external168.py" --repo "$PWD" --out "$PWD/$z/external.json" --roots 2
```

The default sibling Origin166 run path is defined in generate168.py. For offline use extract the archive to a fresh directory with a safe data filter, point Q168_RUN at its run subdirectory and Q168_OLD at its old subdirectory. The archive has 81 current traces, 9 historical traces, 7 CPU observers and the arena learner. The external disk additionally has all 21 checkpoints, build and test logs and the binary. Original and new non-clock regression probe uses `--coevol166 counterfactual tictactoe 4 168` at base and current with outputs ref.jsonl and after.jsonl for audit168.py. No unobserved test is marked passed.

## Sources

- [Sezener and Dayan, 2020](https://proceedings.mlr.press/v124/sezener20a.html) — value of computation in MCTS.
- [Mattar and Daw, 2018](https://doi.org/10.1038/s41593-018-0232-z) — replay utility and need. Here the probability measures a change in the selected action.
- [Shiri, Sharifi and Baniasadi](https://arxiv.org/abs/2510.07600) — Quick-CapsNet inspiration.
- [Dong, Cordonnier and Loukas, 2021](https://arxiv.org/abs/2103.03404) — pure attention collapse under different assumptions. No theorem here attributes the observed low rank to the residual Transformer.
