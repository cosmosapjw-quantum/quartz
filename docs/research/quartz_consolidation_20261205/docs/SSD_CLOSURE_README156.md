# Explicit SSD operational closure

Source: `close_ssd_operations156.py`. This root-owned recovery is specific to
the observed Origin156 USB/UAS failure. It preserves the original scientific,
stage, common, restore and adapter bytes and does not claim the incomplete USB
copy succeeded. No alternate flag can waive its conditions.

## Actual execution order

1. The final pinned `ssd_checkpoint156.py` completes C07–C10 with the original
   stage definitions, admission, drift checks, finalizer and common checkpoint.
   Its immutable evidence is under `OPS/ssd_recovery156/`; the final
   `SSD_PUBLICATION_COMPLETE156.json` still says full restore is pending.
2. Root runs the original pinned `restore156.py` (SHA
   `afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0`)
   for C10 with `--backup-dir` equal to the exact HOT path and obtains the
   complete `READBACK-C10.json`. The native/fit and external runtime probes
   remain mandatory parts of that original command.
3. Root records actual completed CI jobs for the exact published C10 HEAD in
   `OPS/CI_FINAL_OBSERVATION156.json`. A failed CI job remains failed;
   `all_ci_green` is recorded, not required to be true.
4. Run the closure source with the retained Python and `-B`, with no arguments.
   It may be staged in OPS; it reads the fixed C10 research directory and
   does not alter that Git tree. The original155 parent worktree must still
   exist at its unchanged pinned commit.

The closure verifies the original20 publication and drift stages, clean exact
C10 local/remote Git identities, unchanged original155 parent, all20 candidate
weights and nine unique event IDs, final scientific result/harness/mutation
identities, the exact saved restore source bytes, complete historical manifest
and CAS accounting, every restored path's size/mode and post-probe count, and
actual native/external runtime success. It checks both the bundle and harness
identities reported by the full restore. Each C06–C10 SSD state must record its
one successful `syncfs` and directory barrier; C07–C10 dispatch/log identities
must match the final publication receipt.

Source pins include the actual final publisher SHA
`a7c7181a8ec7e9bbaa0697a3d5a6ab484e625d24443b5b4df1c7548a8b25e603`.
The original HOTOPS STATE is read directly as immutable evidence at SHA
`eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2`;
the obsolete state machine is not invoked. Actual controlled-stop and failed
V3 receipts remain pinned. The exact QMC release result SHA
`bda814bb7d0fd624aa964fec158ab558913183824d529cb9dd69b0be22e84d35`
is preserved with its plan: all seven identities received SIGCONT and were
observed out of stopped state. Six D states and one R state are not proof of
CPU or research progress.

## Receipt and scope

The two byte-identical new receipts are `HOT/FINAL_CLOSURE156.json` and
`OPS/FINAL_CLOSURE156.json`, created exclusively. The HOT file and parent are
fsynced and read back before the authoritative OPS twin is written. A prior
attempt is preserved and a second invocation refuses. All input stat
identities and the final clean HEAD are checked before receipt creation.

The schema is `origin156_ssd_operational_closure/v1` and status is
`twenty_stages_published_ssd_restore_verified_usb_copy_incomplete`.
`backup_media` records the exact HOT checkpoint path,
`independent_physical_device: false` and `usb_completion: false`.
The original three duplicate-cleanup prerequisites are explicitly deferred
to the later independently verified curated consolidation; the closure itself
deletes nothing. It opens no file on the failed USB backup and does not repeat
the CAS payload readback or any research trial.

The standalone source review and local tests concern implementation only.
Six small fixture tests use real temporary files and the exact frozen helper
bytes, with synthetic publication/restore evidence and mocked read-only Git
responses. They establish receipt binding/refusal mechanics, not actual C10
publication, native execution, storage restoration or scientific performance.
Actual execution and the final operational receipt remain root-owned.
