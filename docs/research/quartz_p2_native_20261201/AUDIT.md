# Independent audit of QUARTZ (P2 rebuild, 2026-12-01)

Scope: original research question -> formalisation -> algorithm -> consumed
code -> results -> conclusions, for the main lineage (`main`, foundry) and the
Origin/kinetic research lineage.  Every judgement cites a path, commit, run
artefact or derivation.  Numbers from this rebuild's own runs are in
`RESULTS.md`; this file records the audit findings that motivated them.

## 1. Lineage and sources of truth

| Item | Evidence |
|---|---|
| Original question | `15f3a198` (2026-04-09) `docs/QUARTZ_THEORY.md`: root score shaping + adaptive stopping (P_flip) + parallel VL control derived from search statistics |
| Frozen thesis / P2 | `7241ad0c` (2026-07-10) `docs/THESIS.md`: one principle `E[dR]/cost`; P2 = >=30% fewer `nn_evals_per_move` at non-inferior play, Gomoku 7x7 short budget, vs `A1_legacy_base` |
| A1 definition | `scripts/controller_sweep.py:build_anchor_candidates` + `build_base_cfg` (search_profile quartz, vl adaptive, `GatedRefreshLegacy`, root_only_shaping false, prior_refresh 0, gomoku7 cfg: min_visits 15, check_interval 20, c_puct 2, n_threads 4, batch 8, VOC halt) |
| Common ancestor | `5399114` (2026-07-22) |
| Foundry lineage | `agent/local-experiment-foundry` `65e7d3e9`: 12 commits after the ancestor (all 2026-08-18); engine core identical to the ancestor except one line of `src/mcts_server.rs` |
| Origin/kinetic lineage | `research/quartz-origin110-sequential-20261201` `4e9521f9`: 2,841 commits after the ancestor, all 2026-11-20..12-01 (773 on 2026-11-26); 117 study prefixes, ~20-30 stage commits each (R01-R10/C01-C10) |
| Engine drift in Origin lineage | `src/mcts/select.rs` (research `axes`/`proof_plan`/`k25_clock` hooks in `select_core`), `src/mcts/backup.rs` (striped exact moments replace the documented A3-b approximation), `node.rs`, `mod.rs`, `eval.rs`; 23 research-only `mcts_server` commands (`research_connect4_k25_cpu` ... `research_gomoku15_tactical_ladder`); 1,771 Python and 17 Rust/C++ files under `docs/research` |

Consequence: the Origin HEAD is not an A1 reference engine (its legacy
selection/backup path changed); the foundry HEAD is.  This rebuild branches
from `65e7d3e9` (`research/quartz-p2-native-20261201`).

## 2. Are the arrows connected?

| Formal/algorithmic result | Consumed by the A1 runtime path before this rebuild? | Evidence |
|---|---|---|
| Tactical sentinel (1-ply win, 2-ply unique block) | No; module doc: "not yet wired into the live engine" | `src/mcts/policy/tactical.rs` |
| KLLUCBStop / KgStop halt policies | Only through process env `QUARTZ_SEARCH_POLICY`, budget defaulting to 200 unless `halt_mode=fixed`; not part of A1 | `src/mcts_server.rs` (`apply_search_profile`) |
| ArcSwap PolicyCache | Specified, not wired | `docs/CLAIM_LEDGER.md` A4-b |
| Foundry A01 stop council (-27.78% evals) | Feature-gated `idea-foundry`; its anchor was quartz/Fixed-64/single-thread, not A1; quality NI and "first confirmation" withdrawn | `configs/metacontroller_factorial.v1.json`; Origin `docs/CLAIM_LEDGER.md` rows 136-137 |
| Origin SAFE prefix certificate, KG/CTG/Q0 controllers | Research CPU servers on Hex7/Go9/Rapfi lanes; not consumed by gomoku7 `search_nn`; "no NN7 P2 result" | `docs/research/quartz_origin110_sequential_20261201/REPORT110.md` |
| MathHarness bank (16,384 mass, 15 operators) | Not consumed by any runtime path; operators are labels of BUY/SKIP signal variants (INTERACTION, FISH, ENTROPIC, ...); Origin94-style credits recorded with family mean 0.0 | `docs/research/quartz_origin110_sequential_20261201/MATHHARNESS110.json` |
| P2 benchmark itself | The A1 arena in `controller_sweep.py` starts every game from the empty board (deterministic engines give at most 2 distinct games; variety only from 4-thread nondeterminism); no NN7 P2 run with the restored A1 exists in either lineage | `scripts/controller_sweep.py:_arena_dual_cfg_with_clients`; `NEXT110.md` item 1 |

After this rebuild the following arrows are connected and exercised by
the benchmark (all switched per request through `meta_cert`, all in the
production loops of one binary):

| Formal result | Consumed by | Exercised by |
|---|---|---|
| Lemma 1 + Prop. 2 (exact lock) | `MctsEngine::meta_lock_halt` in `run`, `run_quartz`, `run_par_quartz` | arms `L`, `CL`, `C3L`, `C3LI`; serial identity test (80/80 games) |
| Prop. 3 (root certificates) | `meta_root_certificate` / `meta_cert_reply` in gomoku7 `search_nn` | arms `C`, `C3`, `CL`, `C3L`, `C3@1`, shadow `SH` |
| Prop. 4 (decided-leaf values) | `prepare_edge_slots` via `TranspositionTable::decided_leaf` | arms `I`, `C3LI` (build `6d79ea3d`) |
| Pre-existing halt-only policies (KL-LUCB, KG) | `apply_search_profile` hook, one server per side | arms `KLS`, `KGS` (`scripts/p2/p2bench_ext.py`) |

## 3. Root causes of the repeated failures (competing hypotheses)

The task listed hypotheses A-J.  The discriminating evidence obtained here:

1. **The evaluator of the P2 benchmark is uninformative (new, decisive).**  For
   all three locked NN7 checkpoints (41, 101, 211) the policy prior mass on the
   unique non-losing move in must-block positions and on immediate wins equals
   the uniform baseline (0.029 vs 0.029; 0.036-0.037 vs 0.036), under the
   training-time 8-step history encoding, the engine's no-history encoding and
   the t=0-only encoding (`scripts/p2/probe_history.py`, 402 positions from
   real games per model).  The NN7 "bank" is effectively untrained.
2. **A1 at 64 visits cannot see 2-ply tactics with this evaluator.**  In 636
   A1-vs-A1 dev games (shadow certificates, `results_p2/dev1/SH_64__vs__A1_64`)
   41% of A1's searched moves are settled by an exact <=3-ply certificate; A1
   plays the unique block in 8 of 247 must-block positions (3%) and a forced
   win in 69 of 1,186 Win3 positions (6%); an independent pure-Python replay
   confirms the opponent won on the next ply in 115 of 118 sampled block
   positions (`scripts/p2/audit_blocks.py`).  38% of A1's NN evaluations are
   spent in certified positions; the exact budget lock would save only 2.6%
   of visits (0.9% of NN evaluations) because visits are nearly uniform.
3. Hypotheses A and I (headroom / restrictive action space) are supported:
   the Origin controllers chose between buying or skipping more NN
   computation after a paid root readout; with a near-uniform evaluator that
   action space has almost no headroom, while a different computation action
   (cheap exact symbolic proof) has very large headroom.  Hypothesis C is
   supported in the sense that game outcomes are dominated by 2-ply blunders,
   not by refinements of NN value estimates.
4. Hypothesis F/E: Origin development panels were 4-48 games over 4-8
   families (e.g. Origin110 arena: 4-8 games per arm); here 315 D4-deduplicated
   openings, colour-swapped pairs and opening-cluster bootstrap are used.
5. Hypothesis H (process overhead) is supported by the commit record: 2,841
   stage commits in 12 days, ~20 per study, without an NN7 P2 run; 1,771
   research scripts live in `docs/research` rather than in the engine.
6. Hypothesis J (cheaper fixed policy) is tested directly in `RESULTS.md`
   (A1 at reduced budgets and certificate arms at reduced budgets).
7. **The P2 benchmark on the NN7 bank cannot discriminate NN-allocation
   intelligence (development data, `RESULTS.md` sections 4-5).**  A
   controller that spends 4.9% of A1's NN evaluations (`C3@1`: exact probes,
   then a single root search step) scores 0.951 [0.936, 0.965] against
   `A1@64`; halving or quartering A1's own budget is non-inferior on the
   pooled bank (A1@32 0.484, A1@16 0.513), the latter only because
   checkpoints 41 and 101 move in opposite directions.
   On this evaluator NN search beyond the prior is worth little and exact
   2-3-ply tactics decide games, so a metacontroller confined to stopping or
   re-allocating NN search inside A1 (the action space of every earlier
   QUARTZ controller) has almost nothing to gain, and its measured effect is
   dominated by sampling noise unless the benchmark is large.  The earlier
   4-48-game panels could not have established non-inferiority even for a
   neutral intervention (hypotheses A, F, I and J together).
8. Latent runtime issue (not a cause of the weakness above): `search_nn`
   requests carry only the board, so the engine encodes every stone in all 8
   history planes, while training (`encode_board_with_history`) uses true
   history; Origin Python engines used a t=0-only encoding.  Harmless for the
   near-uniform NN7 bank (item 1) but a train/inference mismatch for any
   competent checkpoint.

Summary of the task's competing hypotheses A-J against the evidence of
this rebuild (numbers in `RESULTS.md`):

| Hypothesis | Verdict | Discriminating evidence |
|---|---|---|
| A. too little oracle headroom in the candidate computations | Supported for stop/buy-more-NN actions; refuted for exact-proof actions | lock headroom 0.9% of NN calls (NN7, A1 configuration); certificates cover 39% of A1's NN calls |
| B. enough headroom, poor value estimation/selection | Not the binding cause on NN7 | the exact lock has no estimation error and still saves about 1%; the oracle bound itself is small |
| C. weak link between the VOC proxy and play/economy | Supported on NN7 | NN priors uniform on tactics; outcomes decided by 2-3-ply blunders |
| D. computation bought too late (paid prefix) | Supported | the pre-search certificate gate saves 31% with EXIT1, the in-search lock 7% |
| E. probability model ignores nonstationarity/correlation | Not tested (the controllers here are exact, model-free) | — |
| F. independent-unit count and variance dominate | Supported | foundry 960 games = 320 distinct games on 16 openings; NI not supported once replicates are collapsed |
| G. structural limits of research implementations | Supported | Origin controllers ran in research-only servers, never in gomoku7 `search_nn`; here they run in the production loops |
| H. process overhead | Supported | 2,841 stage commits without an NN7 P2 run |
| I. action space too restrictive | Supported | changing the computation action (proof instead of NN search) produced the effect |
| J. cheaper fixed MCTS is as good | Supported on NN7 (pooled), refuted with EXIT1 | A1@32 vs A1@64: 0.479 (lb95 0.455) on the confirm split at 0.539 cost, through opposite per-checkpoint effects (41: 0.586, 101: 0.371); with EXIT1 0.430, and 0.415 (lb95 0.392) in the pre-registered held-out test (RESULTS.md section 9b) |

## 4. Environment facts (2026-12-01)

Host `cosmosapjw`: Ubuntu 24.04, kernel 7.0, 24 hardware threads, 31 GB RAM,
NVIDIA GF114 (GTX 560) with no driver loaded: no usable CUDA device; the
`AGENTS.md` hardware line (RTX 5070 Ti, 64 GB) is stale.  `./venv` and
`venv-cuda` referenced by AGENTS.md and earlier receipts no longer exist; the
Origin studies used a uv-cache-backed CPU env (`quartz_kinetic33_env`).  This
rebuild uses `~/quantum/research/quartz_p2_env_20261201` (uv, Python 3.12.13,
torch 2.11.0+cpu = the project pin, numpy 2.5.5, scipy 1.18.1).  The host was
shared with unrelated jobs (load average 12-30 at the start, 20-95 during the
benchmark queues); NN-evaluation counts are
unaffected, wall/CPU times are noisy.

## 5. Methodology changes made here

* One native vertical slice instead of a new research binary: the controller
  lives in `src/mcts/meta.rs` + `src/mcts/policy/tactical.rs`, is consumed by
  the production loops and the `search_nn` handler, and is switched per
  request (`meta_cert`), so every arm runs in the same binary and runner.
* A1 is built by the original `controller_sweep` functions; its manifest hash
  (`d7963b7859d8d84a`) is unchanged by the new keys.
* Shadow mode measures headroom inside unmodified A1 searches; analysis-only.
* Development / confirmatory split fixed by a hash of the canonical opening;
  the confirmatory plan is committed before the confirmatory games
  (`PREREG.json`).
* No stage-numbered document chain: one theory file, one audit, one results
  file, raw JSONL and the code.

## 6. Re-analysis of the foundry 960-game confirmatory factorial

Source (read-only): `results/metacontroller_factorial_runs/factorial-confirmatory-frontier-r2-20260818/games.jsonl`
in the main checkout; script `scripts/p2/reanalyze_foundry960.py`; output
`evidence/foundry960_reanalysis.json`.

* The 960 games are 10 blocks (4 cell-vs-anchor, 6 round-robin) x 3
  training seeds x 16 openings x 2 colours.  Every one of the 320 game
  fingerprints (opening, colour, agents, score, both sides' NN evaluations
  and visits per move) is identical for seeds 41, 42 and 43: the seeds are
  exact replicates of deterministic games, so the "seed-level standard
  error 0.0" in the evidence file reflects determinism, not precision.
* The training factor has no behavioural effect: the M00 and M10 primary
  games are identical, and so are M01 and M11 (fraction identical 1.0).  The
  "interaction equivalence passed" verdict is therefore vacuous.
* The runtime contrast thus rests on 32 distinct M01-vs-anchor games against
  32 distinct M00-vs-anchor games.  With the opening as the unit
  (16 clusters): M01 score 0.469 [0.313, 0.625], one-sided lower bound 0.344,
  far below the 0.45 non-inferiority bound; score difference M01 - M00
  -0.031 [-0.188, +0.125].  The compute reduction itself is real: NN
  evaluations per move 0.722 [0.674, 0.773] of M00.
* The anchor of that study was quartz/Fixed-64/single-thread, not
  `A1_legacy_base`.

Conclusion: the foundry result supports a 28% compute reduction of the A01
stop council at unknown quality; it does not support non-inferiority, and it
was not a P2 test (different anchor).  This agrees with the later withdrawal
in the Origin claim ledger.  Status: Refuted as a non-inferiority claim;
compute reduction Empirically supported on 16 openings.

## 7. Runtime defects found during the rebuild

| Defect | Effect | Status |
|---|---|---|
| `NNSearchClient` (via `quartz/qipc.py::launch_rust_server`) opens the server's stderr as a pipe and never reads it | any per-search stderr output eventually blocks the server in `pipe_write`; observed with the KG hook policy (servers blocked after one block of games); the client's 120 s stall timeout then restarts the server | worked around in the P2 comparator wrappers (stderr to a log); the client is unchanged |
| `QUARTZ_SEARCH_POLICY` hook sizes the halt-only policy from the halt mode (`u32::MAX` under `halt_mode=fixed`, 200 otherwise), not from the request's iteration cap | `min_total = 200`: the KL-LUCB and KG stops cannot halt in a search shorter than 200 visits | `QUARTZ_KL_MIN_TOTAL` added (`fda4adf3`), `QUARTZ_KG_MIN_TOTAL` existed; the hook still does not see the request cap |
| Rare search stall (120 s timeout, server restart) on the ordinary A1 path | about one censored search per 600 games; recovered by the client retry, no game lost | recorded per move (`server_restart`); cause not isolated |
| `search_nn` carries no move history (item 8 of section 3) | root encoding differs from training encoding | documented; EXIT1 was trained on the engine's root encoding |
