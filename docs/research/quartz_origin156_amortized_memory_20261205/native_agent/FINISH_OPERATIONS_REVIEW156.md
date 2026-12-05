# Remaining operations serializer: bounded source review

**Corrected source accepted within the requested scope; no remaining concrete blocker found.** No child, remote command, publication, restore or cleanup was executed by this reviewer.

Initial source SHA256: `6386b653d14c08e56adeadce7244ad29b009760a6833995ac091188d98237f27`.

Corrected source SHA256: `93423ca774fd536470105fb20d650e803f0b2552f20d7452fc7728a2944ac193`.

## Corrected issue

The V2 producer creates its dispatch file exclusively and writes JSON directly. The initial serializer read that file as soon as it existed, before waiting for the writer processes to exit. It could therefore read an empty/incomplete file or observe a changing stat even on a successful producer run. Root corrected the order: wait for both actual owned V2 PIDs to disappear, require the dispatch file, then read and validate it. The source was reread at the corrected exact SHA. No new test framework or suite was introduced.

## Scope checks

All seven child source pins match the local reviewed sources. V2 log, dispatch and PLAN/JOURNAL/RESULT names match their producer. The evidence-preservation code uses exclusive independent copies and readback while the writers are already gone. It preserves the resumed C06 log/dispatch and the interrupted attempt02 names expected by the original resume wrapper.

The serializer calls the mirror-only C06 recovery, followed by the unchanged original C07–C10 publisher. It never re-admits C06 or repeats its checkpoint. Each returned nonzero child status stops the sequence, preserves the action log/dispatch and records failure. There is no automatic retry, bypass, stage skip or alternate publication implementation.

The restore command's `C10`, `--backup-dir` and `--scratch-dir` arguments match the pinned parser. C10 restoration itself requires the full historical/current byte verification and runtime probes. The subsequent cleanup helpers retain their own stronger readback/identity gates. HOT cleanup deletes the separate HOT adapter operations directory; it does not delete the main operations directory needed by readiness or interrupted-partial cleanup. The parent's stdout and progress paths are also in that main operations directory, outside the protected roots checked by the cleanup children.

The final ready phase is explicitly for later exact-final-HEAD CI observation and final operational receipt creation. Its flags do not claim either has occurred.

## Preconditions for actual execution

The serializer consumes the existing 46-probe deployment aggregate and final C07 inputs; it does not create them. Root confirmed that the actual deployment probes/aggregate and required documents, finalizer and figures were already complete, and that only final serializer/review uploads remain before launch. This was a root-reported readiness condition, not a new remote observation by this reviewer. Production D writers must remain limited to the authorized stage/finalizer after that freeze.

The reviewed serializer must run with assertions enabled, against the exact checked sources and actual process/receipt identities. A stopped or failed partial transaction requires explicit diagnosis; the serializer must not be rerun to recreate admissions or overwrite failed evidence.

`FINISH_OPERATIONS_SOURCE_CHECKS156.json` records exact child identities and these scope limits. Tests run: 0. Remote calls: 0. Production files changed by this review: 0. Actual completion remains established only by the execution receipts.
