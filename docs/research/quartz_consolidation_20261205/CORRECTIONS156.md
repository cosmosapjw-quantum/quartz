# Actual checkout corrections for Quartz consolidation

The initial 51-file public package remains byte-identical and its original package manifest describes that snapshot. The additional V2 sources and their focused-test receipts are separate correction artifacts. They do not retroactively turn the original package tests into end-to-end operational verification.

## Final M model delivery

The actual first preparation on maintenance commit `58ab8a26d0cbc3b4ae4bab4bc19acaf123a417c5` stopped before any model query because `deployment156/models/chess/1565101/M.bin` was missing. Git's `.gitignore` rule `models/` had excluded all 46 model exports from C10. The original RUN and C10 backup contained the exact original models. All 46 files, totaling 4,881,720 bytes, were compared against the immutable deployment manifest, C10 data manifest, and original exported copies, then added explicitly to the maintenance branch. No model was retrained and the original C10 commit was not rewritten.

Use `materialize_retention156_v2.py` for this maintenance checkout. It permits exactly the 46 expected model additions and verifies their SHA256, size and filesystem mode against C10; every pre-existing required dependency remains unchanged. It rejects missing or extra model additions and altered source/model bytes. The runtime's original Git binding remains unchanged.

## Git modes and filesystem modes

Use `consolidate156_v2.py` for archive verification and cleanup. Git tracks regular-file content and the owner executable bit; it does not preserve all filesystem permission bits such as group write. The corrected Git coverage gate compares the Git executable mode while retaining exact current filesystem-mode verification against the runtime retention manifest, exact SHA/size checks, and exact archive member modes. Restore the recorded repository file modes from `RETENTION_RUNTIME156.json` before the relocated runtime probe when the checkout's umask differs.

## Reproduction scope

Keep the original `consolidation_runtime156.py` beside the V2 materializer. The V2 focused tests are included beside their corresponding sources and require only Python, Git and temporary local files. Their receipts report their own executed counts and source identities. Actual archive/restore/cleanup outcomes are separate operational evidence. The full original raw RUN is deliberately outside the final curated archive; the retained dependency index states the exact active and archived evidence.
