# Origin157 cached-autograd PC implementation

Date: 2026-12-06, Asia/Seoul. Producer: `fit157.py`. Parent retained `fit156.py` SHA-256: `96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3`.

## Changed behavior

`actual_fit(net, data, gaps, mode, artifact_dir, *, api=None)` now accepts `PC`. If no API is supplied it imports `research157`; all focused tests explicitly supplied the actual relocated retained `research156` API. The SmallNet shape remains 256 -> 32 -> policy/value, CPU float32, 48 ordinary SGD updates at learning rate 0.08.

PC constructs one fresh post-base hidden/value snapshot for each correction. Only these computations run under `torch.no_grad()`. The original policy-head call and actual finite-sentinel loss remain on the autograd graph; `torch.autograd.grad` captures base and hinge gradients in the same order as P. The existing affine guard, candidate serialization/load, nonpolicy-byte check, actual serialized base/hinge/value observation, candidate acceptance and full rollback remain. No cached snapshot survives a correction or primary update. Raw target masses are preserved; no normalization was added to primary fits.

P and Q's arithmetic functions were copied from the retained producer. New counters track correction attempts, affine/candidate stages, invoked hidden/value rows, and cached eliminated rows. A source-AST comparison strips only `counts[...] += ...` bookkeeping and verifies eleven inherited arithmetic functions are unchanged. The archive/acceptance schemas identify Origin157; gradient metadata identifies `cached_autograd_before_update` for PC and retains actual fit/API/helper hashes. The parent source hash is included in metadata.

## Work counters

For a successful matched execution, `P.correction_hidden_forward_rows - PC.correction_hidden_forward_rows == PC.cached_avoided_hidden_rows`, and the analogous value-row equality holds. Counters record the invoked computational paths, not hardware FLOP or CPU-time measurements. A fully traversed correction removes two hidden forwards and one value forward; early rejection removes only work that the parent would actually reach. Whole-fit CPU measurements still include all snapshot, validation, serialization and archive work.

## Pre-change red observation

Before writing `fit157.py`, a fresh interpreter loaded the actual API through `consolidation_runtime156.load_context(ROOT, DATA, newTempOutput)` and invoked the inherited producer with `mode='PC'`. It rejected the requested mode with `ValueError: unknown fit mode`. The parent hash and actual API path were appended to `FIT_TESTS157.log`. This established the missing behavior before implementation.

## Verification executed

Command from the new worktree:

```text
PYTHONDONTWRITEBYTECODE=1 ./venv/bin/python -m pytest -q -s docs/research/quartz_origin157_teacher_cache_20261206/test_fit157.py
```

Final run: **14 passed in 4.91 s**, process exit 0. An earlier 13-test pass is preserved in the same log; the added tests cover an actual constant-sentinel-selected maximum and source-level arithmetic preservation.

The four complete 48-step P/PC trajectories used `(actions,batch)=(2,2),(7,3),(49,16),(362,5)`. The 7-action and 362-action cases deliberately have row target masses from 0.7 to 1.3. Every primary/base/hinge/direction archived tensor had identical dtype, shape and raw bytes. Each step's shared guard fields, post-base hash, serialized candidate hash, accepted/rejected status and final model hash matched. Both paths executed 96 extra head-autograd calls; PC executed no algebraic head pullbacks.

| Actions | Batch | P hidden rows | PC hidden rows | Eliminated hidden rows | Eliminated value rows |
|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 196 | 96 | 100 | 4 |
| 7 | 3 | 297 | 144 | 153 | 9 |
| 49 | 16 | 1856 | 768 | 1088 | 320 |
| 362 | 5 | 495 | 240 | 255 | 15 |

The tests additionally verify:

- P157/P156 and Q157/Q156 complete 48-step gradient, decision and model-byte equality on the declared fixture.
- Original autograd on legal/illegal masks, nonunit target mass, rounded max ties, and the actual `-1e9` finite sentinel winning an unsupported best maximum. The latter correctly yields hinge bias gradient `[0,1]`; the rounded three-action tie yields `[1,0,-1]`.
- Snapshot refresh after hidden parameter mutation and no graph attached to cached hidden/value tensors.
- Zero base gradient preserves every parameter byte and leaves the direction stream empty.
- An unsafe step is rejected by the actual saved-model base loss and restores every byte.
- A loaded nonpolicy mutation is rejected before cached candidate evaluation.
- An intentional load failure preserves the real original-gradient prefix and restores the exact post-base checkpoint.
- Negative target support and nonfinite inputs are rejected without renormalization.
- Eleven retained arithmetic-function ASTs agree after removing counters only.

## Scope and identities

This is implementation verification on real Torch/actual retained API with synthetic typed fixtures. It is not a fresh teacher campaign, a heldout improvement claim, a game-strength result, or a CPU-speedup estimate. All test fits have no campaign evidence credit. The source is ready for the root's fresh 414-fit comparison and producer freeze; the primary raw targets, seeds, models and protocol belong to that separate campaign.

`fit157.py` SHA-256: `da9250b8df90f86beba39466abb2ad67525050e198e327e510f4b50ff6c771da`.

`test_fit157.py` SHA-256: `2255aa957c3d182d8caaf39863b58cc8276b42375987d10d85445a89c35a82e0`.

The delegated implementation changed only its four assigned files (`fit157.py`, `test_fit157.py`, this note, and `FIT_TESTS157.log`). It did not modify parent156, the Git index, commits, or the root's campaign coordinator.

Root checkpoint normalized a trailing blank line after the successful test run; executable content is unchanged.
