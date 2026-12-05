# Origin157 pre-freeze independent code review

Date: 2026-12-06 Asia/Seoul. Reviewer: repo_audit, separate from the campaign and fit authors. Reviewed `research157.py` SHA256 `04c3118e3b4692f322611fd46fb3ade4b9a79bda219fa283a853ee2ee777c2de` and the relevant API of `fit157.py` SHA256 `da9250b8df90f86beba39466abb2ad67525050e198e327e510f4b50ff6c771da`. This is a source review before the full campaign outcomes, not a claim that414 fits or1104 games have already completed.

## Decision and closed findings

The reviewed campaign can proceed to its frozen execution. The source review identified one material resume-cost defect and several small provenance gaps; the owner applied and the reviewer re-read the corrections.

| Finding | Applied correction | Review |
|---|---|---|
| Reusing cached per-fit receipts rewrote the lane summary with only the new invocation's short CPU cost, losing the cost of the18 retained fits. | A completed lane summary is now verified and returned immutably. Incomplete-lane invocations append actual parent/native process cost in `finally`; final completion sums all retained invocations. | Correct for the stated invocation boundary. |
| `guard()` did not directly recheck the new157 exclusion file or the frozen model/gate hashes recorded in its own plan. | Added exact exclusion, gate and all frozen-model checks. | Matches frozen157 identities. The inherited156 import guard remains an additional check. |
| Relocation code influenced imports and runtime bindings but was absent from157 producer identities. | Added the actual `consolidation_runtime156.py` file hash. | Correct source closure for this additional producer. |
| Cached fits checked model/plan identity but did not read back original gradient arrays or acceptance identity. | Added gradient/acceptance file hashes and `verify_archive()` on reuse. | Retains actual tensor and correction evidence. |
| Label order was identical in every timed lane. | Rotated the fixed label order by lane/seed, recording it per fit. | Same initial bytes are still deep-copied into every label; paired initialization is preserved. |

No further blocking defect was found in the bounded timing, heldout, label and provenance review. A failed fit's nonempty artifact directory is intentionally retained and refused by `actual_fit`; automatically retrying that failed fit requires a separately named attempt. The current partial-resume behavior skips completed fits and accounts executed invocations; it does not silently overwrite a failed gradient prefix.

## Scientific and labeling checks

- `F/M/G` use their respective teacher targets. `P/PC/Q` all use the same `G` targets and training reference gaps, so the cached-autograd and algebraic correction comparisons do not change the target dataset.
- The primary train targets retain original float32 row mass and masks. The separately implemented normalized float64 frozen-head study has its own scope and costs.
- Calibration and test tensors are passed only to post-fit `measure()`. `actual_fit` receives train data/gaps and uses a fixed final48 updates; heldout scores do not select the checkpoint, correction or stopping time.
- The fresh panel checks exact per-lane full/feature/available semantic keys against retained152–156 exclusions and across new splits. This is not a claim of statistical independence or exhaustive symmetry-orbit exclusion.
- Native model inference is checked against the actual trained model at a calibration root. The final aggregator must verify all414 tolerance receipts rather than infer success from model existence.
- Model comparisons use a common `cpu_fresh156` deployment path. Alias models are explicitly marked as null controls and are not independent strength evidence. Incomplete/error/void outcomes retain null utility, not a fabricated draw.

## Cost boundaries to preserve in reporting

`actual_fit.train_cpu_ns` includes ordinary/correction work, gradient capture, compressed archive readback and the local fit receipt write. The final exported model and native inference outside `actual_fit` belong to the lane-level cost. The lane timer starts after `torch_runtime()`, so cold Torch/import overhead is outside that inner boundary. Teacher/binding/game timers cover native open/bind/search/close and already-written native logs, while their final outer JSON accounting receipt is written after that timer is sampled.

The campaign owner is adding a separate waited-process-tree CPU wrapper to cover cold imports, worker CPU, model export and outer receipt completion. That wrapper is the complete invocation total; it must not be added to its nested lane/native/fit timers. Likewise, `main().client_cpu_ns` under a process pool is only the driver CPU, not the workers' full CPU. Retain both boundaries and give each comparison the correct estimand.

## Related independent checks and handoff

`ASYNC_REPAIR157.md` records a separately executed native red/green conservation repair. Its six-line source change is not credited with this serial campaign's retained native156 binary results. J1–J10 theory scopes and the literal novelty/inherited-mechanism corrections are recorded in `theory157_independent_review.md`.

The Keystone isolation, red, proof and checkpoint reference gates were read. Source ownership and pre-edit status were checked; only the assigned async source and new analysis/review artifacts were edited by this reviewer. Native async red/green evidence is retained and the campaign source findings were independently re-read after correction. Root retains publication/backup ownership.

Next / upcoming task: source-bound aggregation of completed fit, native-game, binding, external and shadow artifacts, with a window0-only binding selection frozen before window1 and an independent final change review.
