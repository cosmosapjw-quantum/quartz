# C06 V2 delta: preserve final authority, avoid duplicate published-CAS reads

V2 is a separate source file. V1 `bde0a3da50b113796af37c9d99f69dd7b5b9f17e57930dd8440dc70ae4969b0a`, its driver, original tests/evidence, and pinned H/C/common remain unchanged. Root has dispatched V2 once; this local handoff has not observed completion or measured a V2 performance gain.

## Actual trigger and no-write boundary

The actual V1 dispatch recorded1014.5648947639856 seconds and exit−2. The pinned root stop receipt reports `phase=plan`, helper `write_bytes=0`, no PLAN/audit, no quarantine, unchanged original partial, and identical C05 publication/STATE. These are storage/preflight observations, not scientific data or algorithm-performance evidence.

V2 requires `OPS/C06_BULK_V1_STOP156.json`, SHA `8819bdf256aecc4e5bdb0bd9f355732632b1862514e765960abfe641b5483824`, in addition to the two original interruption inputs. It checks the actual exited PIDs1704797/1704805, recorded script SHA values, C06 head, stopped dispatch, and exact current STATE/publication hashes against the stop receipt. Both PIDs must remain absent. V1 audit and quarantine paths must be absent before V2 mutation. The recorded actual argv/startticks/IO are preserved in the input; no process-generation data were invented.

## Narrow change in verification work

| Object class | V2 source handling | V2 destination handling |
| --- | --- | --- |
| CAS indexed in C05 with exact unchanged STATE stat | Size/nlink/device/stat checked; full HOT bytes deferred | Exact C05 STATE stat reused, checked again after barrier and before success; no duplicate optional-helper hash |
| Existing unindexed CAS | Size/nlink/device/stat checked; full HOT bytes deferred | Full SHA before staging and again after barrier |
| Absent CAS | Size/nlink/device/stat checked, then complete expected SHA calculated during exclusive copy stream | Full SHA after barrier |
| Metadata except PUBLICATION | Existing full source SHA behavior retained | Existing full destination verification/readback retained |

All source stats are rechecked at the end, including deferred sources. The original `H.mirror('C06')` still runs `package(HOT, full_cas=True)` and then its unchanged external CAS/metadata/authority/bundle/remote/stat gates before publication. Final external C10 full restore remains mandatory. A source marked deferred has not been verified byte-for-byte by optional V2 merely because its destination is already published.

Owned partial quarantine, no-replace exclusive copy, one `syncfs`, directory ancestry fsync, error retention and no automatic mirror remain unchanged. V2 writes its audit to mainOPS `/bulk_preseed156_v2/C06-<time>/`. No source, STATE or publication pin was migrated.

## Exact V2 receipt contract

- Schema: `origin156_C06_bulk_preseed/v2`.
- Success: `unpublished_staging_barrier_and_incremental_readback_verified`.
- `source_CAS_covered_by_manifest` is19089 for the fixed C06 input.
- `source_CAS_stream_hashed` contains only copied CAS digests actually hashed during their source stream. `source_CAS_fully_hashed` is this set's actual size, not19089.
- `source_CAS_deferred_to_original_mirror` is the remaining source CAS set. Together these disjoint sets cover the C06 manifest CAS.
- `destination_CAS_reused_published_C05` and `destination_CAS_fully_hashed_after_barrier` are disjoint and cover all C06 CAS.
- `destination_CAS_fresh_existing_pre_barrier` separately identifies the existing unindexed external CAS read in full before the barrier. Its corresponding HOT source is still deferred unless copied.
- `destinations_fully_hashed_after_barrier` counts actual fresh destination hashes, including metadata; it excludes cached C05 stat reuses.
- `full_HOT_source_validation_deferred_to_original_H_mirror=True` records the mandatory remaining publication gate. V2 never invokes that gate itself.

The separate root V2 resume/partial-cleanup wrappers must bind the actual V2 source/schema/success receipt and these partitions. The old V1 total-source-hash assertion is inapplicable to this honest V2 scope. Preserve the old V1 wrappers; run the unchanged original H mirror only through the reviewed V2 resume after actual success and process exit.

## Delta verification only

Five focused delta tests passed; the13-test V1 suite was not repeated. Instrumented calls show zero optional-helper full hashes of both cached C05 HOT and external CAS; unindexed external CAS receives its two promised reads while its HOT source is correctly deferred. A corrupted deferred HOT source is never labeled byte-verified by V2 and is rejected by the unchanged original mirror before publication. Other delta checks cover reused-CAS stat drift and the new V1-stop phase/PID/audit gates. Metadata/rename/barrier/refusal mechanics retained from V1 are covered by its preserved earlier evidence.

Real temp files and original-mirror integration were used. Mount separation, `syncfs`, census and Git boundaries remain mocked. The V1 runtime failure and V2 source/tests must not be counted as independent scientific performance trials. Root's actual V2 execution and final publication are separate evidence.

V2 delta, raw test/review logs and index are packaged separately from the preserved V1 evidence. Publish only the explicit list in `BULK_V2_VERIFICATION156.json`; exclude unpacked `.log` files from D/Git. This subtask used the stop receipt downloaded locally by root and made no new remote call, signal or production write.
