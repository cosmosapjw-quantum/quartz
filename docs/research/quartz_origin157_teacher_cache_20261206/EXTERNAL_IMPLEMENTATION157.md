# Origin157 external engine and specialist study

## Contract and source lineage

The executable `external157.py` binds the unchanged, verified `external152.py`
game and rule loop through `asset_snapshot156.configured_protocols`. The helper
SHA-256 is `b7a21c9da0b5fa50f8ae1bd45bf0b41d8299f5a31be093daef427df49946af19`.
Copied runtime assets are resolved under the retained DATA directory and checked
against their content-addressed manifest; the code never resolves old live asset
paths. The verified MoHex repair keeps `perform_pre_search=0` and `use_root_data=0`.

The experiment has 19 compatible route–lane pairs, two current Origin157 student
labels F/M at seed 1575101, and both colors: 76 actual game attempts. All native
searches deploy `cpu_fresh156` with the current student's fitted bytes, a model-only
immutable binding, no online memory admission, no learned gate, and no trace
update. This is the retained native binary's genuine arm name. Current F/M labels
describe their training teachers. They do not select different deployment arms.

The eight routes are Stockfish, GNU Go, Rapfi search, Pons, OpenSpiel exact
minimax, MoHex, NN7 X1 policy inference, and Rapfi NNUE policy inference. The latter
two are evaluator-only specialists. Model, executable, and ISA aliases are
recorded as assets and are not counted as independent engine families. No
matching external rule contract is claimed for Korean Go 9/13/19, Omok, or Caro.
Gomoku7 is covered by the exact win4 NN7 specialist, rather than a win5 engine.

F and M have separate immutable subplans and model bindings under
`RUN/external157/{F,M}`. This permits the original game loop to remain unchanged
while its lane-keyed model lookup selects the correct current student. The root
plan orders games by route, color, then F/M, so each comparison is adjacent. The
frozen opening is current Origin157 `play[0]`, shared by students and colors;
opening replay, typed legal actions, and native state identity are checked.

## Actual model and input provenance

Before calibration or games, every model must have the Origin157 fit schema,
completed status, exact lane/label/seed, 48 updates, a nonzero parameter change,
changed final bytes, and the fixed final48 selection rule. Its plan, teacher,
initial model, final model, and fit receipt identities are checked. No metric on
held-out roots selects a model. `INPUTS157.json` locks the driver, inherited rule
helper, current producers, relocation and asset resolvers, native binary,
runtime binaries and weights, panel, fit inputs, fit receipts, and actual models.
`CALIBRATION157.json` and each student plan/binding are immutable. Existing game
receipts are resumed only when their exact cell, source, plan, binding, model,
binary, outcome authority, and compute accounting still agree.

## Declared compute calibration

Calibration uses the first two current calibration roots per route–lane, never a
play result. It makes one legal opponent decision and one current native search
at the same root, using the retained F model solely for native timing. The fixed
opponent parameters are Stockfish 128 nodes/one thread; GNU Go level 1 and seed
1527901; Rapfi 10 ms/one thread; MoHex 16 games, 25 ms, one thread; specialist
policy inference without search. Pons retains its six-second query timeout.

The native CPU target is the median observed opponent decision CPU, clipped to
[1 microsecond, 100 milliseconds]. Both students and both colors use that same
route–lane target. Native physical and logical safety caps are both 4096; a safety
cap may prevent reaching the CPU target and is retained in each native receipt.
If opponent timing is unavailable, or the opponent is an unbounded exact oracle,
the existing lane nominal16 CPU calibration is used and this fallback is explicit.

For persistent external processes, CPU comes from Linux
`clock_getcpuclockid(pid)` followed by `clock_gettime_ns`, measuring the complete
thread-group process clock across a decision request. A failed clock read or
negative delta makes the timing unknown. The earlier per-task `schedstat`
snapshot method remains only a diagnostic proxy: independent review identified
that a thread created and terminated between snapshots could be missed. The
proxy never awards matched-compute status. The whole-process clock avoids that
transient-thread omission and avoids rounding a sub-millisecond decision to zero
CPU ticks. OpenSpiel uses the caller's process CPU for complete
minimax. Pons uses the completed child's `RUSAGE_CHILDREN` delta and includes its
startup; it is an unbounded exact-oracle category. OpenSpiel minimax is also
reported as an unbounded oracle. NN7 additionally retains its own inference CPU
receipt. Calibration probes are separate and contribute zero games.

API scope is documented by the Linux man-pages project:
[clock_getcpuclockid(3)](https://man7.org/linux/man-pages/man3/clock_getcpuclockid.3.html)
obtains the specified process's CPU clock, and
[clock_gettime(2)](https://man7.org/linux/man-pages/man2/clock_gettime.2.html)
defines process CPU time to include every thread in that process.

Each game reports the ratio of mean native complete-search CPU to mean opponent
decision CPU. The declared band is [0.8, 1.25]. The outcome is one of
`MEASURED_IN_BAND`, `MEASURED_OUTSIDE_BAND`, `UNKNOWN`, or `UNBOUNDED_ORACLE`.
Missing decisions, unanswered searches, and missing CPU observations cannot earn
an in-band classification. A resignation's decision cost is included even though
no move was played. A mean ratio inside the band is a compute diagnostic; it does
not match every encountered position or establish a population strength result.

Whole-game CPU is caller process CPU plus child-process CPU, including startup
and model binding. The dedicated native child additionally has its wait4 lifetime
receipt. These are nested accounting views and must not be added together.

## Rule authority and unresolved outcomes

The inherited loop checks typed native legality at every move. Tic-tac-toe,
Connect Four, and Hex also receive full-transcript OpenSpiel legal/player/terminal
and outcome checks. Go uses GNU `final_score` only after exact terminal board
agreement, retains the native raw score and disagreement flag, and records dead,
alive, and seki classifications where available. Japanese cycle void remains
unknown. Native terminal authority governs the other rule-compatible routes;
external resignation has its own player/perspective check.

Protocol failures, illegal actions, timeouts, ply censor, crashes, ambiguous
process exit, and unavailable routes retain null WDL. They are never losses. A
score is removed if clean native/opponent process termination is not established.
Zero-opponent-search wins and wins after an actual opponent search are separate
counters. Unreceipted partial prefixes are retained and require explicit recovery;
the runner does not silently overwrite or replay them.

## Verification and execution status

The implementation includes 14 focused self-checks for complete route coverage,
balanced students, common deployment, verified MoHex repair, CPU task accounting,
and preservation of unknown outcome/compute states. Run with:

```text
./venv/bin/python docs/research/quartz_origin157_teacher_cache_20261206/external157.py selftest
./venv/bin/python docs/research/quartz_origin157_teacher_cache_20261206/external157.py clocktest
./venv/bin/python docs/research/quartz_origin157_teacher_cache_20261206/external157.py run
```

All 14 self-checks ran in the remote venv and exited zero, with no games counted.
The checked source SHA-256 was
`c32116d476a8f7540ef22d4a939187a6c227c2dadf4e0335c242fc08a0646f16`.
Before any external input freeze or engine execution, source review removed the
legacy152 requirement `fit['steps']==48`: actual Origin157 receipts expose
`updates==48`, which remains required. This one-condition correction did not
change the 14 self-check bodies; those earlier test results are not represented
as a rerun of the corrected source. The first engine preparation directly checks
all current fit receipts against the corrected contract.
The process-clock correction above was also made before any calibration/game
input freeze, following independent source review. Actual opponent clock
availability and game measurements are established by the later engine receipts,
not by the prior source-only self-check.
The scoped `clocktest` creates and joins two CPU worker threads entirely between
the parent's snapshots, compares the foreign process clock against the child's
own complete process clock, and preserves the result in
`PROCESS_CLOCK_TEST157.json`. It runs only after other controlled cost windows
close and before external calibration.
The self-check execution and actual calibration/game results are recorded in
`RUN/external157/SELFTEST157.log`,
`CALIBRATION157.json`, raw per-game receipts, and `SUMMARY157.json`. A source-only
self-check is not evidence that an engine match has completed. The final report
must use those actual receipts and retain incomplete/unknown cells explicitly.
