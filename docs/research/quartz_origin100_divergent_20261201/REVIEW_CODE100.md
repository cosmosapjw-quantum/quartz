# Origin100 C09 independent code and evidence review

## Verdict

**Caution for scoped opt-in research publication. The research artifacts can be published with the unresolved CI gate disclosed.**

**Merge/release Review Gate: BLOCKED.** C08 GitHub run `46457495032` failed the Python Ruff formatting gate, so that job's pytest step was skipped. Rust release tests and real-loop smoke passed. The completed local Python diagnosis does not turn this into an all-green CI run.

**Default-policy promotion: NO_GO on the current scientific evidence.** The frozen controllers, native API, negative results, source identities and measured costs can be published as a research unit. The evidence does not establish a general strength improvement, the original P2/A1 noninferiority claim, an end-to-end speed guarantee, or biological FEP/IIT validity.

No unresolved P0 or P1 correctness defect was identified in the reviewed research runtime and analysis paths. One P1 operational release-gate finding remains open, as detailed below. The family-key updater defect and scalar/cell verifier incompatibility were resolved during this bounded review; their original failures are retained. The parent can finish the explicitly authorized C09/C10 research publication with this scoped verdict. No further broad test or review loop is requested.

## Scope and submitted identity

- Reviewer: `/root/review_code100`, a separate delegated read-only reviewer.
- Review interval: C06 input through the completed C08 evidence and the final C09 API-verifier sidecar.
- Branch: `research/quartz-origin100-divergent-20261201`.
- Base: `119a0347bcfb96dbf6f814d38ab9e4fa91cfe790`.
- Submitted C08 HEAD: `3fcd58a0497f7c4409de0e88dc3b00d3669e858a`.
- HEAD tree: `7e4688917d9e8a3066675729fc237f106db4c85d`.
- Submitted-input fingerprint: `e979e3e46583fa60d7cfb3995ff20036bfe386c98555c981983d1ee0f96917d1`.
- Exact input manifest: `REVIEW_INPUT100.json`. It includes final uncommitted sidecar content, REPORT100/NEXT100, CI_STATUS100 and the checkpoint CI-log backup delta, so HEAD alone is not the complete review identity. The pre-CI fingerprint is retained in the manifest.
- Review checks and preserved execution records: `REVIEW_CHECK100.json`, `REVIEW_CHECK100_MAIN.log`, `REVIEW_CHECK100_LEDGER.log`, `REVIEW_CHECK100_FAILURE.log`, and `REVIEW_CI100.json`.

Paths below are relative to the repository unless otherwise stated. `D` denotes `docs/research/quartz_origin100_divergent_20261201`.

The primary source scope was the three native changes in `src/mcts/four_axis.rs`, `src/mcts_server/rapfi_k36.rs`, and `src/bin/quartz_multigame_decomp.rs`; their existing pair99, forced-root hook, selection and proof/readout callers; the NN feature/training/controller path; arena and multigame adapters; receipt validators; family analyses; weight/cost updates; and publication/checkpoint behavior. DESIGN100, CODING_CONTRACT100, THEORY100 with its R6 correction, REVIEW_THEORY100, implementation/verification contracts, frozen plans, raw locks, and final REPORT100/NEXT100 were inspected.

The native request gates remain opt-in. The scalar/table delta is selected before work; bounds are action-specific; ties preserve the incumbent; the forced option performs two visits to the incumbent and then two to the rival in the same tree. Native delta-one arithmetic and the guard retain the prior implementation's path/call behavior on the checked states and games. The new NN controller preserves GEOM continuation and selects only after its stop, using the same paid record and frozen evaluator. These are scoped implementation statements.

## Findings

### P0

None.

### P1

**Open P1 for merge/release: the Python CI gate is not passing. Accepted Caution for the explicitly authorized research-artifact publication.**

- Evidence: `.github/workflows/tests-gate.yml:96–102` runs Ruff before pytest. C08 run `46457495032`, job `141984360172`, returned exit 2 at that gate and skipped pytest. The original 236,908-byte Python job log has SHA `6f892a26b7d89cb6c9edbc381d249259a41984cf95ccbcbed4d67a98a5974836`. `D/CI_STATUS100.json` records all job, diagnostic and provenance evidence.
- Scope: 1,624 paths would be reformatted: 1,600 unchanged BASE files and 24 added Origin100 files, with no modified-existing entries. Thus the gate failure is not wholly preexisting. Ruff also reports parser errors at `docs/research/quartz_kinetic21_20261126/audit_k21.py:136:12` and `docs/research/quartz_origin97_retain_20261130/audit97.py:92:32`. Both files are byte-identical at BASE/C08/current, and the reviewer independently confirmed that CPython parses them. The precise Ruff parser defect was not isolated; these are not demonstrated Python syntax failures.
- Impact: CI green, merge readiness and release readiness cannot be certified. This does not falsify the locked research outcomes or completed targeted implementation checks. Separate local diagnostics reproduced six environment-induced failures at BASE and resolved the same six after environment correction; they do not substitute for the skipped CI test step.
- Bounded disposition: preserve the failed job and all diagnostic attempts, disclose this finding in C09/C10 and keep merge/release blocked. A separately scoped formatter/parser maintenance change and an actual successful CI pytest run are needed before a later release claim. No archive-wide rewrite, silent frozen-source rehash or gate exclusion was performed or requested by this review.

**Resolved P1: JSON opening-family arrays could not be used as weight-update dictionary keys.**

- Evidence: the original `D/weights100.py:27` used `r['family']` directly as a dictionary key, whereas `D/audit_main100.py:374–375` retains the plan's list-valued NN family. The actual retained `WEIGHT_UPDATE100_FAILED1.log` ends with `TypeError: unhashable type: 'list'`.
- Impact: the required C07 evidence-to-proposal update could not complete. This was an implementation/schema defect in the updater; it did not invalidate games, models, native search, or the already computed family analysis.
- Remediation applied by parent: current `D/weights100.py:22` defines a canonical JSON family key and uses it in the NN/Rapfi matches. List and string family identities remain distinct. `WEIGHT_ADAPTER_REPAIR100.json` records source hashes before/after, the actual exception-log hash, and the unchanged pre-failure weight-state hash.
- Resolution evidence: current source SHA `98167c78321302cb6e5daa5876ff8c6a14d27c086bb06f5dddfe70f44d02f64c`; successful `WEIGHT_UPDATE100.json`; an in-memory copy-only updater call accepted the actual list-valued data; independent checks reconstructed all three operator contrasts and the NN/Rapfi proposal formula from the final family rows. The new evidence IDs each occur once, and the expanded bank has 16,384 entries with every old operator retained.
- Tests needed for this submission: satisfied by the actual failed/successful update and the independent final-data check. No second real application is appropriate because the update is intentionally one-shot.

### P2

No unresolved finding blocking the scoped publication.

**Resolved P2: the frozen scalar receipt helper rejected valid Rapfi cell-table requests.**

- Evidence: `D/verify100.py:34` compares the returned delta directly with the request's scalar delta. Native `src/mcts_server/rapfi_k36.rs:188` instead uses `cell_deltas[cell]` when supplied, as allowed by `CODING_CONTRACT100.md:4`. The original `test_native100.py:94–98` checked this path with its own pair verifier and therefore did not expose the shared-helper mismatch.
- Impact: a valid documented cell-table API call could be falsely rejected by the shared validator. The frozen main arena and timing trial use scalar requests, so their recorded results were not affected.
- Remediation applied by the parent-owned API agent: `D/verify_api100.py:18–89` validates request options, reconstructs the cell/rival, checks scalar/table effective delta and mask/guard/audit echoes, checks inactive/proof-bypass behavior, and delegates with a deep-copied effective scalar request. The original `verify100.py` remains byte-identical for frozen evidence.
- Resolution evidence: sidecar SHA `07c04fc60e9cfbe96bc6ec022495a45bfc4d7734d5925bc163fd46b1ecf046d0`; recorded test exit 0; eight reused-state requests and 394 physical evaluator calls; four old-helper cell mismatches reproduced; 63 saved scalar responses reused; 71 total accepts and 31 tamper rejections. The reviewer independently re-fed all eight saved new responses through the final sidecar, with no engine launch.
- Usage boundary: use `verify_api100.verify_rap` for the full scalar/cell API. `verify100` remains the frozen scalar evidence helper. No change to the frozen arena or native executable was needed.

### P3

No unresolved correctness finding.

The generic 5,000-draw wording in WEIGHT_UPDATE_PLAN100 did not describe the separately C06-frozen multigame audit, whose actual code uses 8,192 draws. `ANALYSIS_PROTOCOL100.md:3` and `RESULTS100.md:81` now state the actual protocols and preserve the original records. The main analysis still uses its declared 5,000 draws; no outcome, model, utility formula or posterior run was changed. This documentation discrepancy is closed.

### Nitpicks

None. Cosmetic and preference-level observations were excluded from the review.

## Validation actually executed by this reviewer

The reviewer did not rebuild either binary, run the full regression again, start an evaluator, play any new game, or execute an external publication command.

| Executed read-only check | Observed result |
|---|---|
| Re-hash the 10 main-freeze and 13 multigame-freeze entries, plus native source identities | No mismatch |
| Read and verify decompressed build/regression log hashes | Match the recorded build and regression receipts |
| Independent native receipt arithmetic from the saved parity corpus | 149 raw rows; 144 active pair receipts checked |
| Exact rational interval/clamp check on stored binary floating values | Nine skipped cases certified; minimum exact guard margin 0.011549141223443903 |
| Full-audit nonpair invariants and endpoint arithmetic | 96 full nonpair audits; exact emitted endpoint readout values matched |
| Independent full main-game replay using bitboard winning masks | All 528 terminal games, 5,445 played moves, and 205,393 physical calls matched |
| Independent own-seat accounting and within-family aggregation | All 144 family rows matched; colours and NN checkpoints averaged within the declared 12 families |
| Independent paired contrasts and main Dirichlet posterior recomputation | All 30 pairwise contrasts matched; maximum observed numeric difference 2.2737367544323206e-13 |
| Raw timing pair/output/call and component-total reconstruction | 57 pairs, 114 queries, 19 states, three repetitions/state, 5,100 physical calls |
| Operator/policy updates and censor signal formula | Three operator contrasts, NN/Rapfi proposals, and all seven lane signal intervals matched |
| Weight/cost identity and single-use evidence check | Three new game/cost IDs each present once; prior IDs retained; bank sum 16,384 |
| Cost ledger preservation of playing-strength weights | Before/after masses identical, credits empty, bank unchanged |
| Final API sidecar on archived new requests | All eight accepted offline; zero new engine calls |
| CI classification, original logs and diagnostic provenance | 43 manifest entries re-hashed; both old Ruff-parser files independently matched BASE/C08/current and passed CPython AST parsing |

The independent main replay did not import the project audit functions. It built coordinate winning masks for the registered 7x7 connect-four and 15x15 freestyle rules, checked every recorded move and terminal boundary, reconstructed each seat's signed payoff and own physical-call cost, then rebuilt family rows and posterior endpoints from the locked raw shards.

The native arithmetic check used exact rational representations of the stored floats to check the bound/clamp ordering for the observed skipped cases. This does not constitute a global floating-point proof for arbitrary tree sizes or concurrent use. The actual APIs restrict the relevant roots/budgets and use serial, quiescent forced work.

### Reviewer-check correction retained

The first combined timing/ledger probe completed its timing assertions, then incorrectly required the entire `origin100_updates` list to contain exactly three entries. The actual ledger also retains two earlier handoff/design IDs. That assertion was a reviewer-harness assumption error, not a project failure. The correction limited the exact-once check to the three newly added C07/C08 game/cost IDs and verified uniqueness of the complete five-ID ledger. No project source, outcome, weight or record was edited to obtain the passing result. The failed output and corrected check are retained in the review artifacts.

### Existing implementation evidence read, not rerun by the reviewer

The recorded C06 build has exit 0. The focused native receipt checks report 170 assertions/cases; the two-bin existing regression reports 1,236 executed passes and 105 ignored cases. Shared module tests appear in both binaries, so the pass count is not a count of independent scientific claims. The NN integration has 180 queries; multigame preflight has 91 native queries. The source, raw locks and relevant log hashes were inspected. These are prior implementation evidence, distinct from the reviewer checks above.

The latest CI evidence is separate from those C06 checks. At C08, both `cargo test --release --locked` and its `idea-foundry` feature run succeeded, as did the two-test real-loop CI smoke. The Python job's Ruff gate failed and pytest was skipped.

The parent-owned finite local Python diagnosis recorded: an initial launcher failure with 38 collection errors; a corrected-launch full suite with 1,147 passes, six failures, 20 skips and 15 passing subtests; the same six failures on an isolated BASE worktree; and one corrected-environment run of exactly those six nodes with six passes. Three failures came from child-process Matplotlib paths and three from the diagnostic's `QUARTZ_NO_COMPILE=1` setting. No product-source repair was needed. The full run's exit remains 1; the six-node corrected run's exit is 0. They are not reported as a single full-suite PASS. Local Torch/pytest versions and skipped native/optional cases also differ from GitHub CI, so this is a behavior diagnosis, not an environment-equivalent CI rerun. Exact commands, environments, logs and limits are preserved in CI_STATUS100; the reviewer read and re-hashed them but did not execute those suites.

For multigame, the reviewer inspected the runner, bridge, frozen audit, all lane summaries, censor mathematics and pinned Go-rule source. The reviewer did not write a second independent chess/Go/Hex rules engine or rerun the full multigame suite. That limitation does not undermine the explicitly scoped recorded-rule pilot.

## Scientific and operational acceptance limits

1. **New NN strength is unresolved beyond the observed pilot.** All three new arms improve from GEOM's 58/72 to 59/72 wins at the same single opening-family/checkpoint. Their score gains are not three independent successes. A positive empirical-support Bayesian-bootstrap lower bound cannot supply unobserved negative-family support. PC_ADD/PC_JOINT add no observed win advantage over PAID_PRIOR, while their controller CPU is higher. See `RESULTS100.md:75` and `REPORT100.md:75`.

2. **Delta-one is implementation equivalence, not another likelihood.** The 24 Rapfi paired games and 44 multigame role pairs support same-path/call equivalence with GUARD99. Weight accounting correctly treats GUARD99 as a D100 alias. The constant delta-half contrast is a retained negative result in Rapfi: mean signed-utility change versus the guard is approximately -0.254167. No default promotion follows from its use as a divergent candidate.

3. **The cost claims have explicit units and horizons.** Main utility is signed payoff minus own physical calls times the frozen lane price, not displayed score minus the same price. Multigame censor intervals use realized cost through the registered stopping horizon; they do not bound unobserved full-completion cost. The single B32 selfmirror's paired payoff cancels by the zero-sum rule without imputing a winner.

4. **Rules and family counts constrain transfer.** There are 12 opening-family clusters in each main lane, and only two or four families per multigame lane. Hex rollout/MoHex designs share openings and are not pooled. The three Go5 terminal draws are the pinned OpenSpiel 2.0.2 superko-draw behavior; source `go.cc:225–240,280–283` corroborates that classification. They are distinct from the 11 chess horizon censors.

5. **Native overhead improvement is supported in a narrow measured setting.** Same-state timing preserves moves/calls. The reported aggregate native CPU reduction and the negative native Rapfi paired median are compatible with removing primitive full snapshots/scans. Total Rapfi CPU uncertainty includes zero; one generic state per lane and a loaded, unreserved host do not establish general end-to-end speedup. The extra Python NN controller overhead is visible and is not hidden by the zero-extra-evaluator-call statement.

6. **Original objectives remain separate.** P2/A1 noninferiority, a globally improved controller, zero-tunable original aspirations, and literal cognitive/FEP/IIT claims remain unmet or unresolved as explicitly documented. NEXT100 proposes a bounded native inference port and later new-family work; it does not automatically start that work.

These are accepted limits of the research publication, not reasons to erase failures or suppress the artifacts.

## Tests to add or update

No additional broad test is requested before the scoped research publication. The necessary corrective checks were completed for the updater and full API validator; the CI diagnosis is complete and its failed release gate remains explicit. A future merge/release requires the separately scoped CI repair and a genuine passing run, not repeated local diagnostics. Future native NN inference work must use NEXT100's frozen-model, same-history, safe-mask, tie/call/cache and paired CPU acceptance criteria; that is a separate implementation unit.

## Handoff and Review Gate

- **Research artifact review: Caution; scoped publication can proceed with the disclosed CI failure.**
- **Merge/release CI: Blocked by the Python formatting gate.**
- **Research publication scope: opt-in evidence/artifact publication only; no all-green CI or merge/release claim.**
- **Default promotion: NO_GO.**
- Required final action: parent copies the review artifacts, records the scoped response and open release-gate finding, and completes the already authorized C09/C10 research publication and verified backup.
- First finalization check: preserve reviewed native/model/frozen evidence identities and publish final API/CI receipt hashes; then verify the actual final stage ledger, commit/remote head and recoverable bundle receipt. The reviewed checkpoint delta adds CI100_logs to recursive backup inclusion; existing hash/ancestor cleanup guards are unchanged.
- The C08 HEAD reviewed here is not a claim that C09/C10 publication has already occurred. Final cycle completion must be supported by the parent's actual publication receipts.
- Incremental recovery requires the recorded BASE/history, as REPORT100 states. No independent Dropbox cloud-sync guarantee is inferred from file hash copies.

## Read-only confirmation

This reviewer made no remote repository or runtime file edits, no commits or pushes, and no engine/game launches. The only reviewer-written files are the local C09 report/manifest/check records in the explicitly assigned scratch directory. Source fixes and their bounded native queries were performed by the parent and its implementation agent, whose evidence was reviewed here.

## Checkpoint

- Active sequence/current skill: Origin100 C09 / `keystone:change-review`.
- Completed: independent source/caller/contract review, recorded build/regression evidence inspection, exact receipt checks, independent main raw reconstruction, timing/weight/cost checks, local review of both resolved findings, and final CI classification/provenance.
- Next required owner: parent C09/C10 finalization.
- Blocked: merge/release by the unresolved Ruff gate. Scoped research publication is not blocked by an unclassified result; the CI diagnosis is complete and its limitation is accepted explicitly.
- Next check: preserve submitted runtime/evidence identities, integrate review artifacts, and verify final stage publication/backup receipts.
- Action: **pending pointer to parent**, with no new user permission requested.
- Next / upcoming task: **parent publishes C09 review and completes the authorized C10 closure; no Origin101 execution.**

