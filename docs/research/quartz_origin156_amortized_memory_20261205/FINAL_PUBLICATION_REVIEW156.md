# Final publication helpers: bounded independent source review

**Verdict: no remaining concrete source blocker found in the requested scope. Actual C06 completion, deployment aggregate generation, C07–C10 publication and the final mutation subprocess remain runtime obligations.** This review did not run them.

## Exact reviewed sources

| File | SHA256 |
| --- | --- |
| `finalize_research156.py` | `fc4acb296718cebcfc03c284937589ca75b1092aa4c9831e17d03b17734eb920` |
| `publish_remaining156.py` | `1386b67f22fa9f4431a6d28fbbe630f01a58011587e7816a62c2419142b06226` |
| `stage156.py` | `c599dbad10cd67c6e0aa84ba394f94521e664c7391299fb598998deb9befaa4b` |
| `common156.py` | `0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e` |
| `harness156.py` | `37555e1fca23131379864c24dd5dc82af8f5057ced529c283ca4de1057cf4cee` |
| `credit_results156.py` | `9c1cec99b9fe0a1d2567d39fab4c8682b61126f4e8d2dd24b1f8315b55519f21` |
| `mutation_agent/mutation156.py` | `e5724b0c8cba02204b215029e015807a4cff3aa3e70723929a476144b3c858e1` |
| `storage_agent/hot_backup156.py` | `78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac` |
| `HARNESS_UPDATE_BRIEF156.json` | `7b26a45c4a04713918591043952badf6ee024d9832339503ee039a261a25663a` |
| `native_agent/export_deployment156.py` | `a94a4ac5abdbd41e3646d4be9b05d7c4c652d5fafc379a072e59cdd3fe31fe74` |

## Schema, credit and state checks

`stage156.stage` initializes an `empirical_events` list for every new candidate, updates proposal normalization, appends actual stage history, and only then calls the C10 callback. Therefore the finalizer reads the actual admitted twentieth candidate rather than constructing a prospective copy. Its exact candidate/history set and the required R01–R10/C01–C09 `STAGES156.jsonl` sequence match that call order.

The candidate-listed events must contain nine entries matching the nine unique IDs in `HARNESS_UPDATE156.json`. Neither helper invokes `credit` or `register`; the stage constructor marks admission as adding no empirical credit. The separately copied actual update brief contains nine unique events and binds the original full update report SHA `d283a0039109ff46378c147955af75e1c33ca6e7b33584fe3df2001da58f9877`. Its `after_weights` are explicitly a 15-candidate post-credit snapshot. They must not be mistaken for the final 20-candidate weights or required to retain the same harness file SHA after later admissions. The finalizer correctly reads and records the current twenty-candidate weights.

The completed RESULTS file is pinned to `e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86`. Its population/schema fields used here agree with the source-bound actual analysis interface: two windows, 368 fits, 736 native starts, and 76 external losses. The finalizer also requires empty fixed-logical parity violations. No new scientific trials are implied by recomputing mutation diagnostics.

`MATHHARNESS_FINAL_INPUT156.json` is created from the actual current harness bytes and refuses a differing preexisting file. The exact mutation source pin matches the local reviewed implementation. That implementation accepts `analyze --require-current-complete`, requires the complete current catalogue, reads the bound historical sources and results, and writes the declared coverage fields. The callback checks successful subprocess exit and complete catalogue, and confirms that mutation did not change the allocation file. An existing final attempt log prevents an implicit retry.

`publish_remaining156.py` uses the original `stage` and HOT checkpoint/mirror path, requires completed C06 state, preserves the preceding stage's successful dispatch and log, refuses existing next-attempt files, and does not retry after failure. A callback failure occurs after admission by design; the failure receipt and log preserve that state. Re-invoking the runner to re-admit C10 would be invalid, and the script's own preconditions reject it. Manual diagnosis and an explicit continuation are required after a partial transaction.

The scientific closure status explicitly says it is before the C10 checkpoint. Subsequent publication, external restore, exact-head CI and duplicate cleanup have separate authority. A printed `published_and_mirrored` phase occurs only after the HOT checkpoint call returns; that call includes the external mirror. This source review does not substitute for observing those actual returns.

## Deployment receipt boundary

One concrete interface mismatch was identified before execution: the exporter's actual all-46 SUMMARY uses `manifest.sha256`, `new_fits`, and `new_games`; the finalizer consumes `manifest_sha256`, `new_scientific_fits`, and `new_scientific_games`. Directly copying that SUMMARY as `DEPLOYMENT_ACTUAL156.json` would raise `KeyError` in the C10 callback.

Root confirmed a separate actual aggregate producer with the following mapping:

| Finalizer aggregate field | Actual source |
| --- | --- |
| status | SUMMARY.status |
| completed_probes | SUMMARY.completed_probes, required 46 |
| manifest_sha256 | SUMMARY.manifest.sha256, verified against freshly hashed D manifest |
| new_scientific_fits | SUMMARY.new_fits, required 0 |
| new_scientific_games | SUMMARY.new_games, required 0 |

The aggregate will also retain the original SUMMARY path/SHA/bytes, original manifest identity and all 46 probe receipt identities. Implementation queries are reported as 46; scientific fits/games remain zero. The explicit producer mapping resolves the interface issue at the design boundary, but actual generation and receipt verification are still pending and were not represented as completed here.

## Verification limits

This was a local source review, using the available exact source files and the existing copied update brief. No full harness/campaign tests were added or run, no mutation process was launched, no remote state was read, and no production source was modified. Final helper execution by root remains the integration check. The checked source hashes and these limits are recorded in `FINAL_PUBLICATION_REVIEW_CHECKS156.json`.
