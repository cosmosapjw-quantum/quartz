# Origin156 C06 integration failure and review amendment

## Corrected review conclusion

The earlier `DRIVER_REVIEW156.md` was a limited source review, not a global integration PASS. Its statement that no blocker had been found did not establish readiness of the complete preparation DAG. Actual execution exposed an integration defect that this reviewer missed: the new generator emitted the frozen Origin156 root counts, but called an inherited validator whose counts were fixed for Origin152.

The missed boundary was specific: the caller's generation loop was read, while `learning152.validate_panel` and its fixed counts were not read in that first review. This amendment records that omission rather than retroactively treating the original review as having checked it.

Current conclusion: the panel correction matches the frozen contract under source inspection; its scope is independently confirmed by byte reconstruction and AST identities. Actual attempt02 completion is a separate execution gate and is not asserted here. No production source was changed by this reviewer, and no build, native query, model fit or scientific rerun was started.

## Actual red integration evidence read back

Read-only remote inspection of `quartz_origin156_operations_20261205/preparation_attempt01/panel.log` and `panel.json` confirmed:

- Command: the actual worktree virtual-environment Python, `-B`, `research156.py panel`.
- Original research source SHA256: `b17023a05b3360d7329dfc46efdfcaffaae106555005616e37c3a47a8e0e68ba`.
- Inherited `learning152.py` SHA256 recorded by the run: `44d01d3ba8fe6c71240c8c6f033cf2bacdc50b1c11a306ab59665fe375e12c47`.
- Return code: **1**.
- Concrete failure: `learning152.ContractError: panel shortfall chess/train: 16 != 32`.
- Log SHA256 from the preserved receipt: `08662ee986c84ca89dce507c0d04a6424f038bfc00f82fffd33b1159f16f616b`.
- Recorded wall duration: `3276403009` ns; child CPU: `2470416000` ns. These are failure-attempt costs, not successful experiment results.

The remote helper source itself was then read. Its hardcoded targets are train32/calibration8/test8/play2. The frozen Origin156 contract is train16/calibration4/test4/play2, for 26 roots per lane, 23 lanes and 598 roots total. This is an implementation integration error, not a mathematical failure, unsuccessful root search, changed scientific sample-size choice, or native engine defect.

The parent reported preserving the original failure/source/seed/log under `RUN/failures156/panel_attempt01` as well as the OPS attempt directory. This review read the immutable OPS evidence and worktree source; it did not read the RUN mirror or independently recopy/verify that reported RUN preservation.

## Reviewed correction identities

| Item | SHA256 |
| --- | --- |
| Corrected `research156.py` | `ce66f7fb3363d73cd5ce82351fb490a9a64ae94fbfe669c2bbc05ac5fa6cfce0` |
| `prepare_science156.py` | `091542e5cced2ad060067af54b58d45e7d5c8ea83111be55f52f555318c640fa` |
| Frozen `EXECUTION_CONTRACT156.json` | `fe3586270a4f03d63884a5b0b19aba3fc3b9b79ae88f4e7b445549152fb651f4` |
| Unchanged `fit156.py` | `96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3` |

`validate_panel156` reads `data.root_counts_per_lane` and asserts that it equals the already frozen 16/4/4/2 contract. It requires the exact split-name set, each declared split count, nonterminal roots, recorded-key equality with the actual state, uniqueness of every available full/feature/semantic byte key across accepted splits, and at least eight distinct training episode family IDs. These preserve the inherited key/terminal/uniqueness/minimum-family checks. The generator retains its exclusion against the four prior panels outside the validator.

All three former `L.validate_panel` calls now use `validate_panel156`: the completed individual lane, the assembled complete panel and plan preparation. The generator's counts, root seeds, rejection rules, model files and native search code were not changed by this patch.

To verify that last statement at the byte level, this review removed the inserted validator block in memory, restored the three former callee names, and hashed the reconstructed text. It exactly recovered the previously reviewed source SHA256 `b17023a05b3360d7329dfc46efdfcaffaae106555005616e37c3a47a8e0e68ba`. No reconstructed file was written or executed.

The five current loss/fit API AST hashes were independently recomputed with `ast.dump(..., include_attributes=False)` and matched both transition records:

| Function | AST SHA256 |
| --- | --- |
| `gap_tensors` | `5224ec0900df1b2209c5e03ec3bbca86cf487ee79fd5bdbacb78f730e73542e8` |
| `loss_parts` | `a4ae0a33c28981f4a4757b694662c0328dc90a7cf5fdf74e280b99d08a4b60b8` |
| `loss_parts_from_outputs` | `1d2fbd767d3aa68c8ddeb43028998a051a4e5dea53c0f64cfa5a97b62e3265b5` |
| `measure` | `93137862c378e8ce63d67f0930c462a490f6fdbb05cfcc6ff8435f000f57305f` |
| `actual_fit` | `7f08bfd213c02fb728b346462af09d10926cebb299771c9df31b01caec992007` |

This establishes the stated source-dependency scope only. It does not reuse an old whole-module test result as a test of the new preparation path.

## Preparation identity pinning review

The corrected preparation driver now records the exact relevant source/binary inputs and phase-specific upstream artifacts before and after each phase. Successful historical receipts require the same command, zero return code, matching before-input map and unchanged log hash. Source changes no longer silently reuse the old probes, which closes the ordinary stale-success case identified in the first review. Failed process return codes and unreceipted logs block silent reuse and retain evidence for diagnosis.

The phases distinguish generated outputs from their immutable inputs: panel receives prior panels, model users receive frozen/epoch models, later phases receive the frozen panel/calibration, gate training receives acquisition identity, and campaign phases receive the plan/release plus relevant teachers or trained models. These are source/input identity checks, not a proof of every transitive external dependency.

One conditional residual resume defect remains at SHA091542: the receipt is written before checking `input_sha256_after == input_sha256`, but the resume branch checks only the recorded before map. If a phase exits zero but fails that after-input assertion, and the changed input is subsequently restored to its original bytes, a later resume could accept the recorded zero return code even though the phase-level validation had failed. The required reuse condition is

```python
old['input_sha256_after'] == old['input_sha256'] == inputs
```

or an equivalently explicit successful-validation field checked at resume. The parent was informed. This is not evidence that such a mutation occurred in attempt02 and is not a request to mutate its source while it is running. It must be addressed before resuming a zero-exit phase whose post-input validation failed; that prior attempt must remain preserved.

## Remaining execution boundary

At review time the parent reported attempt02 running under the corrected source. The successful corrected panel, probes, gate acquisition/training and final readiness receipts were not inspected in this amendment. They must be reported from their actual outputs. The native 50 focused tests and ten-query wire acceptance remain valid for their original native source scope; they did not and could not establish the inherited Python panel-validator contract.
