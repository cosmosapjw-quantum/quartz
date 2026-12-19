# Drift watchdog, N00 (attempt 1, 2026-12-15)

## Original motivation (first commit 15f3a1986a00, README)

QUARTZ = **Q**-value **U**ncertainty–**A**daptive **R**oot-risk **T**ree search, **Z**ero-tunable. The
README describes a Rust MCTS engine (tree-parallel search, transposition table, progressive widening,
adaptive virtual loss), a QUARTZ controller (uncertainty-aware search policy, adaptive stopping by
P_flip, prior refresh) and a Python self-play and training loop in which the Rust engine is the only
search engine.

## Where each idea lives at the S base (v1.1.0 source, `d6273994`; S = plan commit `bfefd9b1`)

| Original idea | Current code (S base) | Status |
|---|---|---|
| Q-value uncertainty | `src/mcts/observer166.rs`: `ObserverPrediction166` (L82: mean and std of the relative-gap change, `cov_top12`, `q10/q50/q90`, `p_flip`, `pred_gain`, `pred_log_cost_us`, `sync_regime_score`) produced by the PlasticCTM CPU observer (`step_observer`, L538) with online ridge feedback (`ridge_update` L442, `observe_feedback` L475); `src/mcts/quartz.rs` controller statistics (`sigma_q`, `hbar_eff`) | Kept. The uncertainty now comes from a learned CPU observer corrected online by realized residuals, in addition to tree statistics. |
| Adaptive stopping (P_flip) | `src/mcts/quartz.rs` `HaltMode {Fixed, SimpleThreshold, VOC}` (L201) in `QuartzController::should_stop` (L2227): the original P_flip stopping. Production `quartz_prod` (`controller166.rs` `choose_action_with_context`, L209; QuartzProd arm L352) never returns Stop while budget remains ("Zero-Salvage KKT dominance"; coevol166 test L4661 asserts no early stop on a non-forced root under HardBudget). It allocates each block to `CpuFastBlock`, `FocusTop2Block` or `GpuEval` by VOC-per-cost ratios. P_flip survives as the bound on predicted gain (`feasible_gain`, L751: ±2·p_flip) and the observer-invocation gate `should_invoke_observer_with_visits` (L92) skips the observer on a stable root (TV change < 0.05, gap change < 0.02, no flip, fewer than 4 blocks since). | **Drift.** Adaptive stopping is not active in production under HardBudget; the production controller allocates compute instead of stopping. Any v1.2 deadline rule that ends a search early reintroduces stopping and must be argued and tested as a policy change (class B). |
| Root risk | `p_flip`; `src/mcts/coevol166.rs` `tactical_safe_veto173` (L2003) and `select_best_safe_edge173` (L2207), the production root-safety veto in the final move choice | Kept, extended with a safety veto. |
| Value of computation | `controller166.rs` `blended_voc` (L169: Gaussian plus three-quantile VOC), dual shadow price ρ (`update_dual_shadow_price`, L156), `choose_action_with_context` (L209) over the actions `[cpu_fast, focus_top2, gpu_eval]` | Added after the README (Origin166–174). |
| Zero-tunable | Global constants in the decision laws: EMA weights 0.75/0.25, ρ scale 0.15 clamped to [0.002, 0.5], scarcity clamp [0.5, 8], VOC weights 0.25/0.45/0.30, stop thresholds 0.05 / 0.02 / 4 blocks, `min_blocks` 2, `n_total` 64, conformal threshold 0.35 | **Drift.** No per-game or per-run tuning exists, so "zero-tunable" holds in that sense; the controller does carry fixed design constants. New v1.2 work must not add per-lane tables or tuned thresholds without a derivation (plan rule: no Optuna, no per-game thresholds). |
| Roles of the networks | `controller166.rs` header: every computation choice follows an explicit mathematical decision law that consumes only statistical predictions from `ObserverPrediction166`; spec invariant `cpu_observer_role` | Kept. The CPU network predicts; the mathematical controller decides. The GPU QCN is the shared evaluator (spec invariant `same_evaluator_arena`). |
| Time | README: no wall-clock deadline. Production: 8 ms HardBudget, VirtualClock (Origin173/174), gate G_PROD_04. The controller already consumes cost predictions: `cost_ms` from `pred_log_cost_us` (L231) and the deadline guard `remaining_ns > gpu_call_budget_ns`; the non-default `QuartzVoiLc174` arm uses a fixed `reserve_us = 350` and an upper time bound. | New axis. v1.2 extends root-risk control to deadline risk; that control must stay an explicit decision law that consumes cost predictions, and a fixed reserve such as 350 µs is a design constant to derive (R05), not to tune per lane. |

## Drift risks for this run

1. A latency reserve tuned per lane would break "zero-tunable" and the no-per-game-tuning rule.
2. A learned cost predictor that decides continue or stop by itself would break the controller role; it
   may only feed an explicit bound (R05, M03).
3. Counting fewer simulations as a speed-up (plan rule 11) would confuse search quantity with
   implementation cost.
4. Carrying C14R's `src/games` changes into S would break the spec invariant `no_src_games_edits`; they
   stay in the research path F.

Each later node re-checks this table against the code it touches and records any change here.

## R01 (attempt 1, 2026-12-15T06:38:49Z)

Compared the contract with the original motivation and the S code. The contract keeps the controller as
the only decider: class-B changes are judged by direct games and their own deadline contract, and a network
replacing a controller decision is an excluded method. No tuned constant is added: P8 keeps the v1.1.0
static reserve (600 µs) as a design constant until a class-B reserve policy derives a replacement. The
time axes separate search time (the spec quantity) from client round trips, so a deadline result cannot be
read as a cost result. Drift status: unchanged from N00 (two recorded drifts: no early stop in production
under HardBudget; fixed design constants in the decision laws).

## R02 (attempt 1, 2026-12-15T06:44:45Z)

Lineage over Origin165–174, v1.1.0 and the v1.2 opt rounds (1,517 rows) was compared with the original
motivation. Two inherited mechanisms drift from it: (1) the MathHarness weights still give 15.2% of the
operator mass to `teacher_transfer` (309 of 1,392 rules), a transfer operator that the plan and the spec
invariant I9 exclude from new work; (2) the weights were documented as including latency cost, but the cost
field they read does not exist in the rule rows, so latency never entered them (`mathharness_check.json`).
Neither changes the S code; both are scheduled for C05. The v1.1.0 quiet-window re-run 1 (G_PROD_04 fail at
load 13–22, 8117.6 µs and 4 block-0 overruns) confirms that the deadline problem is present in the release,
not only under heavy load.

## R03 (attempt 1, 2026-12-15T06:53:09Z)

The original motivation (uncertainty-aware stopping: search until the decision is unlikely to
change, within the time a request may take) is now checked against the deadline evidence. The
v1.1.0 quiet-run failures are block-0 overruns, i.e. time spent before the controller makes any
decision; the production controller's KKT allocation never sees them. Drift recorded: the
deadline was treated as a pad on top of the controller, not as a quantity the controller
reasons about. R03 restores the original framing (risk of the decision's cost, stated per
request) and adds the first-stage term that the in-loop pads cannot cover. R01's
`server_request` wording was corrected against the code; O5 was resized before any game for
power at true equality.

## R04 (attempt 1, 2026-12-15T06:56:11Z)

Nine candidates were derived from recorded components (R02 lineage IDs as parents) and the three
sources named in the plan. Each keeps the controller a mathematical rule: the observer and any
fitted model only supply costs, survival bounds or calibration levels. Two original concepts come
back in explicit form: root risk (K-R04-01 states it per request) and P_flip stopping (K-R04-05,
K-R04-06 bring Stop back, priced or provably safe). The MathHarness priors used to order the
candidates are the corrected weights (latency term read from the rows' `us` field,
teacher_transfer excluded); the published weights are reported next to them, and the order is a
proposal order, not a selection.

## R05 (attempt 1, 2026-12-15T06:59:01Z)

The derivation puts the original "root risk" idea on a provable footing: the risk of missing the
deadline is a quantity with a budget per request (Proposition 1) or per lane (Proposition 2), and
the controller spends it. The original P_flip stopping comes back only where it is exact
(locked decision under decide162) or where an account makes early stopping pay. The derivation
also withdraws a claim that a quick reading of the literature would invite: the deterministic
long-run bound of adaptive conformal inference does not hold here because the most conservative
action can still miss the deadline.

## R06 (attempt 1, 2026-12-15T07:04:27Z)

The independent checks keep the per-request risk framing (Proposition 1 holds, and it runs 1.6–1.7
times the simulations of a pad sized for the loaded tail at low and shared load) and narrow three
claims: the anytime-valid sequence works only on separated blocks, the ledger needs stall state
within the request, and adaptive conformal feedback calibrates only while irreducible misses stay
below the target. The original zero-tunable aim is not met by any pad: R06-02 shows a static pad
must be sized for the worst regime and then wastes search in every other regime, which is the
quantitative reason to replace it with a conditional rule.

## R07 (attempt 1, 2026-12-15T07:06:31Z)

The pilot ties the theory back to the recorded v1.1.0 behaviour. The reserve problem is not a
load-average problem: with the same binary, a lower-load window had two to three times the
non-search overhead of a load-30 window, and a static reserve calibrated in one window fails in
the other. This supports the original motivation (decide from evidence observed in the current
search, not from fixed constants) and adds a concrete conditioning variable, the request's own
pre-search time. The pilot also found and fixed a defect in its own leak detector before using
it: the first version missed a policy that reads the request's own latency.

## R08 (attempt 1, 2026-12-15T07:08:01Z)

The selection keeps the controller mathematical and moves the deadline inside its reasoning: the
selected policy B is the risk ledger with stall state, the bounded first stage and, for the 8 ms
service profile, a conditioned reserve. The learned component (M01) only supplies a survival
estimate and has to beat the analytic parent to be used. Everything whose benefit is not shown
(priced risk, risk accounts, active locked-decision stops) is deferred, and the v1.1.0 static
pads stay as an arm in every comparison.

## R09 (attempt 1, 2026-12-15T07:09:17Z)

Each quantity of the selected rule now has a Rust home, an input time, a fallback that stops
rather than continues, a test (mostly the R06 fixtures) and a consumer whose removal is an arm of
the M03 ablation. The mapping keeps the controller's own decision functions untouched
(choose_action and the KKT allocation); the deadline module only decides whether another step may
run. The check script found two broken test references in the first draft (a fixture that does
not exist and a parse artifact) and they were fixed before closing.

## R10 (attempt 1, 2026-12-15T07:11:02Z)

Theory frozen. The risk budgets are derived from the release gate's own sample sizes (24 serial
queries per lane make two exceedances a failure, and every C04 query must be free of block-0
overruns), so they are global constants, not per-game settings, in line with the zero-tunable
aim. All R01–R09 artifacts were re-hashed and the deterministic scripts re-run from a fresh clone
of the remote evidence branch; every output was byte-identical. Further theory changes start a
new attempt.

## C01 (attempt 1, 2026-12-15T07:15:25Z)

The release path starts from exactly the v1.1.0 binary (bit-identical rebuild), so every later
difference on S is attributable to a v1.2 change. C14R, whose largest gains came from src/games
changes, is kept as the comparator that shows what the frozen spec leaves on the table. No
drift from the motivation at this node; the identity rule (hash, not version string) is recorded
because three different binaries print the same version.

## C02 (attempt 1, 2026-12-19T05:01:53Z)

Origin165–174 and 15f3a198: choose_action_with_context still decides, with observer predictions as inputs. No per-game knobs or distillation. New negative control compares sparse visit field presence independently of equality. Legacy GPU evidence cannot establish distribution parity.

## C03 (attempt 1, 2026-12-19T05:03:04Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. New exclusion list catches C02 move seed offsets crossing split boundaries.

## C04 (attempt 1, 2026-12-19T05:04:04Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Runner death caused duplicate output. Supervisor retains lock through completion; rerun reduced two outputs to one.

## C05 (attempt 1, 2026-12-19T05:13:14Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. The new diagnostic compares block timing on/off at identical virtual decisions. 9 lanes and two checkpoints. No promotion or gate claim.

## M02 (attempt 1, 2026-12-19T05:18:21Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. K-R04-08 common TT path only. Reviewed 144 moves in each of three modes and all four AB/BA pairs. No game edits or policy changes.

## M01 (attempt 1, 2026-12-19T05:19:00Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. CPU cost closure and lagged switch predictor both failed exploratory comparison. M01 data source 43c9e580 C05, independent of the M02 TT port.

## M03 (attempt 1, 2026-12-19T05:23:30Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Verified input intervention and removal against mathematical controller. Reject reduced-work pseudo-speedup. No learned policy selected.

## C06 (attempt 1, 2026-12-19T05:32:48Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Isolate launcher path identity from scientific evidence. Keep first red run and the archive controls.

## C06 (attempt 2, 2026-12-19T05:33:02Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Clean binary tested against reconstructed original 165 records and live cap eviction. Candidate version remains pre-RC.

## C07 (attempt 2, 2026-12-19T05:35:55Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Retain both terminal and valid responses and all GPU openings. Missing inherited module blocks external testing only.

## C07 (attempt 3, 2026-12-19T05:36:01Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. A only. CPU terminal errors explicit. No credit for reducing visits. Warm trajectories terminate independently across modes, always identical in a matched pair.

## C08 (attempt 3, 2026-12-19T05:49:34Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Cost gain is workload-dependent. Worse RTT despite more simulations. Do not move a missed P8 target to the other scope. Reopen M03 under a new identity. No confirmatory data accessed.

## M03 (attempt 4, 2026-12-19T05:51:45Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. One 1250 us terminal reserve from prior p99 across 18 strata, caller-specified via RequestTiming110. Never a speed claim. No per-game parameter. Diagnostic eligibility only.

## C06 (attempt 4, 2026-12-19T05:51:52Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Explicit deployment parameter only, default and code unchanged. Retain prior red suite and skips. Rerun affected protocol cases.

## C07 (attempt 4, 2026-12-19T05:52:00Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Explicit reserve affects wall time only. Rechecked laws and real evaluator responses in the wall pilot. No change in virtual code or model.

## C08 (attempt 4, 2026-12-19T06:03:44Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Signed-off scope for research progression only. Compare separate server and arena170 search clocks. P8 achieved by a policy change at a work cost, not a CPU speed gain.

## G01 (attempt 4, 2026-12-19T06:07:11Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Diagnostic only. Zero scored games. Cross-role overlap audited separately. Do not open direct or training sets.

## C03 (attempt 5, 2026-12-19T06:07:18Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. R01 opening exclusion enforced without weakening the target. Four lanes previously had no independent confirmation openings. R03 clustering remains within role only.

## C04 (attempt 5, 2026-12-19T06:07:56Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Confirm unchanged runner and one execution across two calls with split self-check

## C05 (attempt 5, 2026-12-19T06:08:16Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Check all diagnostic controls and disjoint schedule generation, inherit original block-cost traces only

## M01 (attempt 5, 2026-12-19T06:08:25Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Recover both native AutoSim attempts and replicate residual scores exactly, child still rejected

## M02 (attempt 5, 2026-12-19T06:08:48Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Re-run fixed work on both clean binaries, all normal warm cold decision fields checked

## M03 (attempt 5, 2026-12-19T06:10:23Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Consume 1250 us wall reserve on separate exploratory openings and measure simulation cost

## C06 (attempt 5, 2026-12-19T06:10:38Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Recheck all source and binary identities, inherit original full regression and rerun 64 controls

## C07 (attempt 5, 2026-12-19T06:10:46Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Rechecked relevant original controls and raw input identity. New split validated by exact moves, never by seed alone. Legacy parity fixtures unchanged, new exploratory openings checked for legality on the real evaluator

## C08 (attempt 5, 2026-12-19T06:34:39Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Global request slack trades search work for lower client RTT. Replay raw key intersections and keep shared stratum separate. No default change or strength inference.

## G01 (attempt 5, 2026-12-19T07:13:13Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Separate optional reserve, implementation and controller effects. Reject mismatched checkpoints, never count unfinished games as actual draws, retain bounds.

## G02 (attempt 5, 2026-12-19T07:13:58Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Fixed maps to FixedV5Eb. A string comparison aborted generation. Preserve all bytes and repeat on the same frozen inputs without tuning.

## G02 (attempt 6, 2026-12-19T07:48:36Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. No teacher, no tuning. Equal-count and time-prefix diagnostics separate. No learned controller. New Gen2 nondegradation is distinct from unresolved paired train deltas.

## C09 (attempt 6, 2026-12-19T07:51:25Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Check cold, warm, TT grouping, missing visits and C14 reward drift, evaluation labels and censoring. Require downstream version revalidation.

## C01 (attempt 7, 2026-12-19T07:56:39Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Two clean v1.2.0 releases agree and reject stale versions. Frozen S and F boundaries retained.

## C02 (attempt 7, 2026-12-19T07:56:54Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Re-resolve callsites on the release tree. Retain reproductions of unchanged legacy tools.

## C03 (attempt 7, 2026-12-19T07:57:09Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Verify schedules and exclusions. Retain all red fixtures and preregister exact version-only replications.

## C04 (attempt 7, 2026-12-19T07:57:23Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Recheck idempotent launch and exact toolchain after version transition.

## C05 (attempt 7, 2026-12-19T07:57:37Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Recheck missing visits, failed histories and logging on the shipping binary. Original discovery traces stay immutable.

## M01 (attempt 7, 2026-12-19T07:57:50Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Recover both native AutoSim attempts and replicate residual scores exactly, child still rejected

## M02 (attempt 7, 2026-12-19T07:58:19Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Re-run fixed work on both clean binaries, all normal warm cold decision fields checked

## M03 (attempt 7, 2026-12-19T07:59:53Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Rerun 5400 paired reserve comparisons on the shipping bytes. Keep the default unchanged.

## C06 (attempt 7, 2026-12-19T08:02:38Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Full Rust, Foundry, contract, Python, server, replay and legacy cross-checks on 1.2.0.

## C07 (attempt 7, 2026-12-19T08:05:10Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Recount virtual parity, CPU and GPU, live tier and controller checks, fixed work and game rules on 1.2.0.

## C08 (attempt 7, 2026-12-19T08:55:23Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Global request slack trades search work for lower client RTT. Replay raw key intersections and keep shared stratum separate. No default change or strength inference.

## G01 (attempt 7, 2026-12-19T09:33:45Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Complete 3456 same-checkpoint direct games, separate reserve diagnostic and six control suites. No superiority claim.

## G02 (attempt 7, 2026-12-19T10:04:26Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Verify 72 paired fits and 9 Gen2 fits. Retain the shipping weights and separate the exploratory panel effects.

## C09 (attempt 7, 2026-12-19T10:08:23Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Replay request-level evidence, controls, evaluation labels, panel ancestry and BT. Review all raw manifests and repeat the CPU and contract tests.

## C10 (attempt 7, 2026-12-19T10:08:56Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Freeze the exact server, model digests, observers, Cargo SBOM, license files and installation guide.

## A01 (attempt 7, 2026-12-19T10:15:50Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Two restored builds match all shipping bytes. Independent reviewer approves 51 clauses and five invariants. Six tamper controls rejected.

## A02 (attempt 7, 2026-12-19T10:16:27Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. RC_VERIFIED after external restore, isolated CPU and dual-checkpoint GPU serving, 1.1.0 rollback and 1.2.0 return.

## P01 (attempt 7, 2026-12-19T10:17:43Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Publish the verified commit on a new release branch and annotated tag. Verify remote peeled identity and all five assets.

## P02 (attempt 7, 2026-12-19T10:19:25Z)

15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. Version alignment, frozen games, no new model. Download five GitHub assets into an empty directory, verify all bytes and source, run CPU and both GPU checkpoints, roll back to v1.1.0 and return.
