# C06 V2 staging: bounded delta review

**Verdict: no concrete blocker found in the V2 delta or its reviewed consumers. Five independent delta tests passed. The V1 general suite was not rerun.** Root reported one actual V2 launch after this source review; no actual V2 completion, speedup or mirror publication is asserted here.

## Sources and retained history

| Artifact | SHA256 |
| --- | --- |
| V2 helper | `fc218544d1ba0ea1064d52f294385da2d042ba2c444784461ad38cf1f1faaee4` |
| V2 delta tests | `38821b379f8cb34f162e2792fd48558f84b4b1ec1c6dbb1b151372afd421076e` |
| Preserved V1 helper | `bde0a3da50b113796af37c9d99f69dd7b5b9f17e57930dd8440dc70ae4969b0a` |
| Actual V1 prewrite-stop receipt | `8819bdf256aecc4e5bdb0bd9f355732632b1862514e765960abfe641b5483824` |
| Original HOT adapter | `78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac` |
| V2 run wrapper | `d4e227dfd7b373ced2932a79644f9f3ac052c52762aec8fb59b8aef7729b7703` |
| V2 mirror-only resume | `9722cc86d91349d2cf1771768c64d2a772ec0a136116df65baaed438a9dad7c9` |
| V2-authority partial cleanup | `6a0691c787fd1b357156938d650e4f17398acc8b0741bd3c02bbcb5897a37fbe` |

The downloaded actual stop receipt was read locally and matched its pinned SHA. It records V1 being interrupted in planning, before PLAN/audit/quarantine creation, with unchanged original partial and publication/STATE. V2 checks that receipt, its exact current STATE/publication identities, preserved V1 scripts, absence of its recorded PIDs, and fresh prewrite boundaries. It does not reinterpret the interrupted V1 attempt as success. The V1 helper and prior test evidence remain unchanged.

## What changed and what remains deferred

V2 reuses only a published C05 external CAS object whose complete current stat equals the exact saved C05 STATE stat. It does not call that reuse a fresh byte hash. Missing destinations are copied with the unchanged exclusive stream-hash/no-replace path. Unindexed existing external CAS is fully hashed before staging and again after the synchronization barrier. Metadata is fully hashed. The prior single syncfs, directory ancestry synchronization, partial quarantine and no-publication boundaries remain unchanged.

Unlike V1, V2 does not fully read every HOT CAS before staging. It checks their metadata and hashes a missing destination's source in the actual copy stream. HOT sources for already existing destinations remain explicitly deferred to the unchanged original `H.mirror('C06')`, which still uses `full_cas=True` before publication. Therefore an unindexed external object receives full pre/post destination hashes while its un-copied HOT source can still be deferred; these are distinct scopes.

The result reports actual streamed source hashes and deferred source digests separately, and partitions all 19,089 manifest CAS digests into published-stat-reused versus freshly verified external sets. `source_CAS_fully_hashed` is the actual copied-source count, not 19,089. Full final external C10 restoration is still required. No source pin, adapter publication gate, scientific input or allocation was changed.

## Five independent delta checks

One local invocation ran only `V2DeltaTests`: **5 tests, 0 failures, 0 errors**. `INDEPENDENT_BULK_V2_CHECKS156.json` preserves the source/input identities and raw log SHA `60ed0651d88d3b77949cd9ca04a1b7cb2b03e76d5ede1737e3c70afb54b9addb`.

The checks established that exact published C05 CAS incurs no full source/destination reads in V2; copied-source and deferred-source sets match the actual operations; unindexed existing external CAS is hashed before and after the barrier; the original mirror later fully hashes HOT and unknown external objects; corrupted deferred HOT is not claimed verified and makes the original mirror refuse before C05 publication/STATE advances; and C05 stat drift or invalid V1-stop/fresh-boundary evidence causes refusal with material preserved.

These are real temporary-file and original-mirror tests on temporary packages. syncfs, mount independence, census and Git/remote boundaries are mocked. They do not establish production storage support or runtime performance. The original 13-test V1 suite was not repeated.

## Consumer deltas

The separate V2 run wrapper pins the final helper SHA and keeps V1's helper/wrapper bytes intact. The resume wrapper accepts the V2 status/schema, checks the streamed/deferred and reused/fresh disjoint partitions against the exact HOT manifest digest set, retains the H16/C05/HEAD conditions, and invokes only the original mirror. It does not admit a candidate or repeat a checkpoint. Actual helper exit 0 and its precise receipt remain prerequisites.

The partial-cleanup update changes only the V2 dispatch filename, audit directory, success status and helper source SHA. Its exact BEFORE-through-AFTER deletion/exception AST has SHA `3e2b2230a8ebb573e09baa0480d03b06f8e7173ae2e8a5d53ff654f693806a73`, identical to the prior version verified by two focused post-unlink failure fixtures. `native_agent/PARTIAL_CLEANUP_V2_AUTHORITY_REVIEW156.json` binds this equivalence to the original fixture receipt. Those tests were not rerun. The final C10/restore/canonical-CAS prerequisites remain unchanged.

No remote calls or production edits were performed by this reviewer. The actual V2 attempt, later original mirror and final cleanup are controlled and observed by root. This document is a delta review, not a new scientific trial or a storage-completion receipt.
