# Origin155 restoration integration repair

Status: **local implementation verified; full C09 restore not run by this review**.

## Source authority and scope

The actual remote `docs/research/quartz_origin155_causal_memory_20261205/restore155.py`
was read before edits. Its 30,208 bytes have SHA-256
`10ea53357e7b5e0c012121f043ce87a82a8129c5f842b00683cef61e9bce3634`.
The byte-identical original is retained as `restore155_before.py`; `SOURCE155.json`
records this provenance. The repair is only in the owned local `restore_agent`
directory. No remote files, frozen scientific sources, common helper, native
implementation, fit code, gate parameters, or scientific data were changed.

## Findings and repair

1. **Confirmed blocking path defects.** The inherited docs and RUN constants used
   `quartz_origin155_cpu_memory_20261205` and
   `quartz_origin155_cpu_memory_run_20261205`. Actual155 Git paths, common155,
   asset_snapshot155 and external155 all use `causal_memory`. Both constants now
   match the actual module layout. A regression test copies and imports the real
   adapter, asset resolver and common helper in a temporary canonical repo; their
   derived ROOT/RUN agree, without importing research155 or pyspiel.
2. **Confirmed isolation gap.** The external probe cleared PYTHONPATH but allowed
   inherited PYTHONHOME and user site loading before the copied adapter's own
   environment cleaning. The restore environment now clears both Python path
   overrides and sets PYTHONNOUSERSITE=1. The selected ambient virtual environment
   and its normal site packages remain prerequisites; this is not a full Python
   environment image.
3. **Copied input binding.** Before either probe, the helper checks canonical
   sibling RUN layout and byte/size/mode identity for the binary, actual155 P model
   `learning155/models/tictactoe/1555101/P.bin`, G/C/zero-fixture gates, fresh155
   panel, and inherited asset manifest. The copied155 adapter/common and copied
   154/152 helper identities are recorded. The same inputs are checked after both
   probes. The native probe independently verifies gate SHA before spawning and
   gate FNV/byte identity on every applicable native response; native gate digest
   remains explicitly noncryptographic, with SHA supplied by the CAS manifest.
4. **Runtime receipt validation.** The external receipt now binds restored ROOT,
   RUN, runtime root, fresh155 panel, copied helper/resolver, native binary,
   pyspiel bytes, and the exact manifest runtime map. Each row is reconciled with
   the expected engine/lane and decision count; zero games/native searches and
   clean process exits are checked per row. These are added consistency guards,
   not a claim that existing runtime-c06-001 results were incorrect.
5. **Mechanical counts.** The unchanged native sequence is 25 search requests:
   1 terminal, 7 mixed resource/controller queries, 17 same-seed revival queries.
   There are 24 nonterminal requests and 91 completed iterations when the intended
   predicates pass: `3 + 4 + 4 + 4 + 4 + 4 + 0 + 17*4`. Physical evaluator calls
   are measured and summed, never inferred from this iteration count. The helper
   now asserts 25/91 before claiming success. The external sequence remains 8
   routes and 9 decisions: 7 fresh155 openings plus 2 retained MoHex failure-prefix
   regressions; it performs zero native searches and creates zero campaign games.

## Deliberately preserved heritage and boundaries

`ASSET_BACKUP154.json`, the copied154 asset resolver, the copied152 protocol helper,
and MoHex154 failed-prefix diagnostics are intentional inherited authorities.
Their paths remain unchanged. The external restore-probe CLI branches before
research155 initialization, so the restoration operation does not import or bind
the live research driver. The inherited asset resolver takes explicit restored
ROOT/RUN paths; the155 adapter binds the copied `mcts_demo155` before rule probes.

Exact source/runtime modes remain mandatory. The storage reviewer reported that
the external fuseblk mount presents both chmod(0775) and chmod(0644) as 0777; that
mount is unsuitable for materialized scratch restoration. This repair does not
relax mode verification or choose a scratch device for the parent.

`build_restore155.py` is a local historical one-off and is absent from the remote
docs deliverable. It was not modified or executed. **Do not rerun it:** the broad
154-to155 replacement would recreate these stale paths and overwrite the reviewed
additional guards. Its original SHA is recorded in `GENERATOR155.json`. Publish
the final reviewed helper directly.

## Validation actually performed

- Baseline run on the preserved original: exit 1, 12 tests; 2 confirmed failures
  (layout and Python environment isolation), plus 34 subtest errors because the
  new guard functions did not yet exist. These errors are not 34 pre-existing bugs.
  The reproducible failure log uses a minimal synthetic environment. The first
  raw attempt is retained privately and excluded from the publication set.
- Final `python origin155_build/restore_agent/test_restore155.py`: exit 0,
  **14 tests passed**. Tests cover relocated actual module imports, SHA binding,
  missing P/no F fallback, modified/symlink gates, exact executable modes,
  pre-spawn native input rejection, stale RUN layout, copied runtime paths,
  source identities, per-route work counts, and failed process exits. All fixture
  executables are inert bytes; no native or engine process was run.
- Syntax compilation of both changed Python sources: passed.
- Read-only validation of already-existing remote
  `external155/diagnostics/runtime-c06-001/RUNTIME_PROBE155.json`: passed with
  8 routes, 9 decisions and 35 runtime paths checked. Receipt SHA-256 is
  `91438299640d99df37250a4eb42b551ef251e5057a894b5026b50f4963091fd1`.
  The new validator executed in memory with Python `-B`; no source upload,
  pycache write, native search, engine decision or training job was performed.

The local tests and existing-receipt validation are not an independent restore
execution. The parent must still publish a stage containing the reviewed helper,
then run its matching manifest-bound helper against that published stage using a
mode-preserving scratch filesystem. The helper intentionally requires its own
SHA and common155 SHA to match the selected stage's restore_tools identities.

## Handoff

Upload `restore155.py`, `test_restore155.py`, `RESTORE_REVIEW155.json`, this note,
and the selected evidence listed in the JSON receipt after the parent checkpoint.
Tests are portable to the docs directory when co-located with the copied common
and external adapter files. No Git commit, push, cleanup, restore execution or
scientific execution was performed by this bounded repair task.
