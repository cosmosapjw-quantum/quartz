# Origin156 explicit consolidation lists

`assemble_consolidation156.py` creates the two JSON inputs accepted by the
unchanged `consolidate156.py` archive and cleanup-planning commands. It creates
no archive, deletes nothing, sends no signals, changes no Git state, and calls
no research model. Its only writes are three new JSON files in a new output
directory. Actual execution requires original C10 operational closure, the
completed active materialization, and the maintenance repository HEAD.

The final archive pathname is supplied later to the generic archive command.
The assembler has no archive-device assumption. `--external156` identifies the
canonical directory containing the completed original publication/restore
metadata; it can differ from the original external mount. The assembler
recognizes the two explicit complete closure contracts detailed below.
Unknown or incomplete closures are refused. The original external
directory and an alternate supplied backup directory are distinct retirement
requests if both still exist; neither is deleted by this program.

## Explicit invocation

Use the pinned retained Python with `-B`. The old source/RUN and completed
backup directories must remain unchanged until the archive verifier and the
later cleanup gates finish.

```sh
python -B assemble_consolidation156.py \
  --repo /home/cosmosapjw/Dropbox/personal_projects/quartz \
  --repo-head MAINTENANCE_COMMIT_SHA \
  --active /home/cosmosapjw/quantum/research/quartz_current_data_20261205 \
  --inventory ORIGINAL_INVENTORY156_JSON \
  --inventory-sha256 a1addc62041ad9793f324b51fa36d899e1d96677b567d8946bd6967b4cf5798c \
  --c10-manifest COMPLETED_BACKUP_DIRECTORY/MANIFEST-C10.json \
  --c10-sha256 ORIGINAL_C10_MANIFEST_SHA \
  --external156 COMPLETED_BACKUP_DIRECTORY \
  --history-selection OPS/consolidation156/history_selection_v4/HISTORY_SELECTION156.json \
  --history-selection-sha256 77fe4c72a70edf31d92aba5466b918822c214d6304972ed41798b21bda4bb72d \
  --sibling-backups OPS/consolidation156/SIBLING_BACKUPS_INVENTORY156.json \
  --sibling-backups-sha256 83c7e2cfcb1a7c49231be1c543788d8ab945161d85889d7978d90e420bce6c58 \
  --legacy-unique OPS/consolidation156/legacy_unique_compact/LEGACY_UNIQUE_COMPACTION156.json \
  --legacy-unique-sha256 7209842961dfffbd9ec69a711b503eda9e3b905b6d82e258390cbad0a4548004 \
  --auxiliary-scope OPS/consolidation156/AUXILIARY_SCOPE156.json \
  --bundle ALL_REFS_BUNDLE \
  --bundle-receipt BUNDLE_RECEIPT_JSON \
  --bundle-receipt-sha256 BUNDLE_RECEIPT_SHA \
  --qmc-guard-session EXACT_COMPLETED_SESSION \
  --output NEW_OPS_DIRECTORY
```

Replace the uppercase path/identity placeholders with actual absolute values.
`OPS` is `/home/cosmosapjw/quantum/research/quartz_origin156_operations_20261205`.
The optional selection SHA arguments verify the supplied input bytes when
present; the C10 pin is mandatory. Every loaded authority's actual SHA, size,
mode and stable stat identity are recorded even when its optional CLI pin is
omitted. The root repository, old RUN and OPS remain the fixed156 roots. The
new maintenance HEAD must contain the original C10 commit as an ancestor, and
the all-refs bundle receipt must match its current refs and registered tips.

## Outputs and use

`ARCHIVE_PLAN156.json` has schema `origin156_archive_plan/v1`, with explicit
`files` rows containing `source`, `archive_path`, `role`, `expected_stat`, and
an expected `sha256` wherever the source authority supplies one.
`CLEANUP_REQUEST156.json` has schema `origin156_cleanup_request/v1`, explicit
`paths` rows with `path`, `kind`, `reason`, and root `identity`.
`ASSEMBLY156.json` pins both output files and records counts and claim scope.

Pass the archive plan and its recorded SHA to the generic `archive` command.
Only that later command streams and hashes all retained payloads. After its
independent full restore/verification and the fresh 46-model runtime probe,
pass the cleanup request and SHA to `plan-cleanup`; that command performs the
fresh recursive metadata seal. Actual `cleanup` still requires the original
closure, the archive verification, and the portable runtime gate. The
assembler does not call any of these commands automatically.

## Retention scope

| Source | Archive namespace / handling |
|---|---|
| Historical selection v4 | Its original `history/` and `private_overlays/` paths; dirty source, receipts and explicit retirement metadata preserved |
| Sibling backup inventory | Its selected `legacy_backups/` receipts and source; no old CAS/bundle trees copied |
| Legacy unique compaction | All 22 recovered selected payloads plus its selection index |
| Exact auxiliary scope | Six full-hash-checked FRG/audit payload sources and the pinned scope index; the duplicate audit payload is included once, with both source identities retained |
| Active canonical directory | Every regular member under `active156/`; data rows must match the dependency index and C10; runtime manifest and exclusion projection pins checked |
| `NEXT157_DEPENDENCY_INDEX.archive_only_data` | Original RUN bytes under `evidence156/`, with C10 SHA/size/mode expectations; no additional active data copy |
| Git history | One `git_bundle` role plus one matching `git_bundle_receipt`; no full checkout copy |
| Original publication | All 20 top-level manifests selected by the exact ledger, the ledger, full C10 readback and final closure |
| Final operational evidence | Exact C10 CI observation and `ci_final156/*` once; selected stable final JSON receipts; QMC session PLAN/RESULT in a private namespace |
| Environment | Exact observed `REPRODUCIBLE_ENVIRONMENT156.json` and `requirements-retained156.txt` pins; no environment installation or full environment archive |

Literal duplicate source paths are included once and aliases are recorded.
The byte-identical OPS/external final closure is retained as one payload plus
both authority identities. This is not a general content-addressed deduplicator;
different source paths with coincident bytes can remain separate where their
paths/modes are meaningful. All archive names are unique, including aliases,
with file/prefix collisions refused. Symlink sources or ancestors are refused.
The auxiliary six-file selection is the single fixed exception to ordinary
path-based deduplication: all six payloads are read and hashed against the
fixed scope-index SHA before an identical audit payload is collapsed. The
five literal retirement roots preserve the FRG PDF/ZIP and small audit and
worktree metadata in the archive; no other Dropbox/home/tmp location is
newly admitted. The cross-project MQFT ZIP is left in place.

Only the active directory is recursively enumerated by the assembler; cleanup
roots receive individual `lstat` calls, not a recursive metadata scan.

The whole original C10 manifest is preserved as historical coverage metadata.
The new archive is explicitly a curated subset and does **not** contain the
former full RUN or all 368 raw student gradient archives. Current structured
cost/game/teacher/fit/acceptance evidence is retained according to the exact
dependency index; the selected eight P/Q diagnostic capsules and three gate
gradient archives remain active. No new scientific fit, game, credit update,
or full-368 numerical re-audit is claimed.

## Retirement request scope

Original inventory roots, the 172 sibling inventory roots and the five exact
auxiliary roots supply the
explicit candidate set. The primary checkout, common Git directory, live
`p2_env`, base uv Python, OPS, active canonical data, and the three MQFT paths
are protected. Only the primary checkout's four generated subtrees, known
cache leaves and exact private-context file can be selected; tracked files
under generated subtrees cause refusal. Registered worktrees retain
`kind=worktree`, and the current156 worktree is last. Literal backup symlinks
are requested as `kind=symlink` without following their targets. Missing old
roots are recorded as already absent. Nested ordinary candidates are covered
by one explicit ancestor, while a registered worktree cannot be hidden by
that collapse. The generic helper remains responsible for fresh process,
archive, runtime, source and tree-seal checks before any deletion.

## Explicit SSD recovery contract

Following the observed USB/UAS failure and controlled stop, the root-owned
publication driver promotes HOT to the same-device SSD checkpoint backend.
For this protocol use `--external156` with the exact HOT path. The assembler
and generic cleanup gate recognize exactly two complete closure contracts:
the original external-restore closure, and
`origin156_ssd_operational_closure/v1` with status
`twenty_stages_published_ssd_restore_verified_usb_copy_incomplete`.
The latter requires the fixed HOT path, no independent-device claim, USB
completion false, the original pinned full restore, exact stopped-writer and
immutable legacy-STATE pins, full path/mode/post-probe coverage, and the same
20-stage/Git/native/external-runtime conditions. The alternate schema is not
a permissive override flag.

The new closure producer is `close_ssd_operations156.py`. It additionally
verifies all five SSD stage states, four actual dispatches and logs, the
original restore's full historical accounting, exact final CI and the pinned
seven-process QMC release observation. It writes a durable HOT receipt before
the matching OPS receipt. It does not invoke the obsolete three cleanup
prerequisites or open the failed USB backup. Its receipt explicitly defers
duplicate cleanup to the independently verified curated archive.

For this contract the archive includes the exact SSD STARTED/completion,
C06–C10 state, C07–C10 dispatch/log and preserved stop/failure receipts. Both
HOT and HOTOPS, plus the original external backup directories, enter the
explicit later cleanup request. The final single archive path is independently
provided to the generic archive CLI; the selected destination is a healthy
SSD path and no cloud synchronization or independent-device backup is claimed.

## Validation status

Local synthetic fixtures exercise the original generic helper's actual
`validate_rows` and `safe_targets` schemas, alias and collision handling,
changed source identities, C10 metadata disagreement, failed closure,
projection drift, symlink refusal, primary tracked-file refusal, missing roots,
and alternate backup metadata location. The fixture bundle bytes are openly
synthetic and are never passed to bundle verification. Existing generic
archive/restore/delete tests are not rerun here. Actual C10 assembly and the
real consolidated archive remain root-owned operational work.
