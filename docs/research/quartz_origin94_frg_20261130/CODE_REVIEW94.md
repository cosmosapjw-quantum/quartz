# Origin94 C9 independent implementation review

## Verdict

**Caution — reviewed research evidence is ready for parent admission; no unresolved material correctness blocker remains for this completed run.** The learned policies were not promoted by the frozen CAL rules. This verdict covers the recorded experiment, accounting, model/selection identities, and the inactive corrected successor snapshot. It does not certify P2, a calibrated posterior, or a performance improvement of the new FRG operators.

This is one bounded independent C9 review of implementation that was unseen during my earlier theory review. The parent and native implementer found the audit/provenance issues listed below; this reviewer independently traced their mechanisms, inspected their repairs, and checked the resulting evidence. No scientific source/model/raw-data mutation, game execution, commit, or publication was performed by this reviewer. Only review artifacts were written locally and copied to remote D94 at the parent's explicit final request.

Base: `b88f087ec5c432013ddb5bfbf316dea31a96ed14`. Review observed source evolution from the supplied `60b7a0cc1cbd9d64669e3c7c28173170884e6cac` through `0cef54edcc8180ef6ac9cb7471985e6fb6118dfe`; parent subsequently reported ARENA publication `e7b9d832a70c31aa7c3d06725fbab5cd0ab2243f`. Exact artifact hashes below bind the review across later documentation commits.

## Findings and closure

### P0 / P1

None remaining in the reviewed research-run scope.

### P2 — C9-01: mutable request history corrupted derived metadata; recovered and corrected

**Object:** frozen `rapfi94.py:execute` constructed `q.history=h`, sent its JSON synchronously, then returned the same dictionary in a saved row. `play` and `cont` subsequently appended to that list. Stored request histories therefore became final trajectories although the native engine had received the correct earlier prefix.

**Impact and evidence:** `RAPFI_ALIAS94.json` identifies 9,226 affected metadata rows among 9,340 checked rows, including every one of the 8,016 ARENA move rows. This is a provenance/recording defect. It did not change gameplay after transmission: native `receipt.history` is an independently parsed copy, and all receipts were verified against reconstructed trajectory prefixes. The full alias check also verifies that each corrupted request equals its exact eventual game/screen-list target, with corresponding seed/cap/lock/move/call receipts. All six raw shards remain unchanged.

**Historical repair:** the auditor reconstructs the request history from an independently accumulated trajectory, after checking the exact alias relation and native prefix. It does not rewrite raw records or claim byte identity for the corrupted derived request. Final audit SHA `533eafc015c1907c430728324b32066450e3ad541a773851886a417ecaa31c93` completed successfully.

**Successor correction:** `rapfi94_safe.py` uses `history=h.copy()`. Its SHA is `4117315cfcc58f98be4745d9095b0747b05f5a0b427b1c175da438b4d7ea6760`. It requires a fresh explicit context and run directory, identifies its own source, refuses the old plan, and passes context into spawned workers. The executed runner remains SHA `e48f8cdc40fa7d5a55da2a0c2705e329a3f617a83afe126d0cc4baa825f5bb80`.

The implementer's `RAPFI_SAFE_TEST94.json` records eight targeted checks: actual old `execute` reproduces the alias under mocked transport; corrected `execute` owns its history; old-context/old-plan/source-mismatch paths reject. Scientific receipt verification is deliberately stubbed only to isolate ownership. This is an ownership/activation regression, not a new engine/game validation. I inspected its source, diff, and result; no campaign was rerun. **Closed for historical evidence and the stated successor correction.**

### P2 — C9-02: nondeterministic proof timing was treated as scientific payload

**Object:** the original Rapfi auditor compared entire repeated partial-proof objects. The measured `wall_ns` and `cold.wall_ns` fields differ between executions even when bounds and certificates agree.

**Repair:** semantic comparison excludes the measured `wall_ns` fields while preserving the non-timing proof content. First occurrences still undergo independent proof replay; repeated occurrences must match the resulting semantic object. `RAPFI_AUDIT_REPAIR94.json` preserves old/intermediate/final auditor identities and the observed failure. Models, runner, native binary, and raw games were unchanged. The completed audit checked 1,321 distinct proof histories. **Closed.**

### Resolved execution-environment issue

The initial small-NN audit invoked `git show` outside the repository. `AUDIT94_CWD_REPAIR.json` records the narrow `git -C ROOT show` repair, old/new auditor hashes, and no data/model/runner changes. The repaired audit completed with exit 0 and verified candidate/model freeze bytes against Git. This was an auditor invocation error, not a scientific or game-runtime failure.

### P3 / Nitpicks

None raised. No generic hardening or additional campaign is required to close this review.

## Runtime and model trace

**Small NN:** `arena94.frozen → common94.search → policy92.callback(SX2) → policy94.readout → SequentialResident.early`. The callback leaves acquisition/stopping under frozen SX2 and changes only eligible stopped stage-1/2 recommendations with distinct, safe current/previous moves. It reads the live snapshot, not future continuation labels. Disabled, continuing, unchanged-action, and missing-model paths retain their declared behavior.

The actual `policy83.predict` path was read. It returns (h(x)\Sigma), (h=x^TPx), for uncertainty of conditional means; it does not use predictive covariance ((1+h)\Sigma). The output scale restores cost from normalization by 16 to physical NN calls. `policy94.net_score` includes the cross term in (v^T\Sigma v), (v=(1,-0.01)). The diagonal version is an explicit ablation. The entropic score is explicitly a moment-matched Gaussian working approximation to the MNIW/Student posterior, with fixed beta=2, rather than an exact Student exponential moment.

The WITNESS models share one family weight draw across all eight stage/context cells. Independent enumeration of all 256 deterministic masks reproduced stored F04 mask 213 and FX1 mask 65, with objectives 0.0964347064198963 and 0.10692059852930125. No randomized LP probability was silently rounded. These objectives describe the supplied empirical law set; they are not coverage certificates.

**Actual proposal weights:** all 16,384 mutation-bank entries were reconstructed from stored multiplicities; continuous masses, clipped/shrunk association updates, and consumed probabilities agree. The source actually passes that repeated-token bank to the inherited mutation operator. `HARNESS_LINEAGE94.md` correctly distinguishes development associations and inherited historical summaries from new independent evidence. New94 CAL/ARENA outcomes do not enter `fit94`; old93 ARENA is explicitly development data.

**Rapfi:** the only changed production source surface is opt-in `probe94` in `src/mcts_server/rapfi_k36.rs`. It requires locked K48, cap64, budget88, no horizons, and no post93; proof exits occur before the callback. At the first actual resident probe, a strict typed choice can retain cap64 or raise it to96. Later physical-call and visit receipts retain the cap/lock checks. The Python model uses only that prefix. Paired labels use the same reached history/seed and fixed Q96/B128/reset continuation; root incremental cost remains in the high-minus-low contrast, including unchanged final moves.

Both native and small-NN execution timers were traced. Rapfi timing covers parent/engine/bridge execution and excludes the separately recorded receipt/proof audit. CPU and physical NN calls remain separate quantities.

## Independent validation and source identity

`c9_readonly_checks.py` completed successfully with **15 checks**: 11 frozen execution files, candidate bytes, frozen NN binary, three checkpoint assets, actual mutation weights, both deterministic witness optima, split sizes, integer CAL selection, and Rapfi source/assets/TRAIN–CAL model bindings.

`c9_pair_checks.py` completed with **exit 0 in 8.15 s**. It independently checked exact cross-arm job/seed/color identity, complete expected episode sets, trajectory prefixes, row ownership, and scalar payoff identities for 1,152 NN CAL games, 4,608 NN ARENA games, and 288 Rapfi ARENA games. It also replayed 1,468 Rapfi probe decisions using frozen prefix features and independently evaluated model means. This is implementation/record conformity; terminal-proof replay and bootstrap computation are the separate completed project audits.

| Object | SHA-256 |
|---|---|
| Frozen NN candidates | `7da7435c4a0b5953d3f634ca87f901e69ff307c849bece7e178ae55fc04c9816` |
| Frozen selected NN model | `9bcd32daea9d26d5d05d0b86fbc46c607a324302ff4d851bf1d82829dd0978ba` |
| NN binary | `451900233f31b936ea6b73aed2a78d96d87a2ae271f83160a5aec9fd92406bdd` |
| Rapfi binary | `3732ced263c7afc24853bf93102fd1ee1ea2e9e9c7c43243cb24b5dc59bf4927` |
| Frozen Rapfi selected model | `5562d8fc15fab45b2d9d3cab03ed13d244ee8010759f797f159aaf56665da637` |
| Final NN audit result | `f53e9197b62081f232ed10f84e0e17da60a882cbadf4b3da2712c11b07e1fe4b` |
| Final Rapfi audit result | `a619c1a5d7b467ef7efa87783e52b44684f65ffb0b6b4970a4e644f5ebe3699f` |

Additional per-file identities are in `C9_CHECKS94.json`. The actual source files, callers, and generated records were inspected; this is not approval based only on green tests.

## Empirical gates and admissible conclusion

**Small NN:** the completed audit verifies 76 fresh families, no overlap with 5,457 prior families, CAL 1,152 games/38,998 calls, and ARENA 4,608 games/152,934 calls. Counts include all tested arms and both sides as recorded. CAL contained zero eligible FRG changed stops. Its strict score/net selector therefore correctly retained COMPACT_GEOM. ARENA had only three eligible stops per candidate, so it provides very little direct discrimination between the proposed conditional readouts. Each new candidate and SX2 scored 0.8055556 with 214 own NN calls across its 288 games, versus COMPACT_GEOM's same score and 190 own calls. The new operators have no demonstrated whole-game advantage in this run.

**Rapfi:** TRAIN and CAL had 22 and 16 first-probe paired labels, with only one changed final move in each split. The frozen CAL rule retained Q64. The completed full audit covers 9,340 move records, 328 terminal games including continuations, and 646,805 NNUE calls; its ARENA is 288 games/543,861 calls. Against Q64, PROBE_LEARN had score difference +0.03125 with exploratory family-bootstrap interval [−0.0416667,0.1041667], and signed priced-net difference −0.6182083 with interval [−1.2425938,−0.1473313]. Q64 versus Q96 saved 34.3851% NN calls per own move in the point estimate, with interval [28.1800%,39.1390%], while score difference was −0.03125 with interval [−0.1041667,0.0416667].

These are marginal exploratory intervals. Neither a 30% lower-bound claim nor the original A1/noninferiority P2 gate follows. The frozen selections and negative/weak empirical findings should be preserved; they do not refute the underlying covariance or common-law mathematics.

## Handoff and checkpoint

- **Review Gate:** PASS for truthful closeout of this research cycle with the recovered provenance and explicit empirical limits; no new learned-policy promotion.
- **Blockers:** none remaining for that scope.
- **Next action:** parent integrates this C9 record, retains the executed runner/raw identities and inactive safe successor, and completes C10 claim admission/handoff.
- **Scope stop:** no new campaign, model refit, additional review tree, or source change is authorized by this reviewer verdict.
- **Next / upcoming task:** parent C10 closeout using the final audit identities above.

`skill_context_used`: PhysMath Research Loop 1.3.0 SKILL.md and CODING_LOOP C9, reused POLICY_INTEGRATION/SUBAGENT_MODE; Keystone change-review and its review/checkpoint references. Its review lenses were applied within one bounded pass; user/parent scope overrides recursive delegation or shipping. Review artifacts are the only writes made by this task.
