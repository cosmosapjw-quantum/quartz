# Origin153 standalone backup and restore review

## Review basis and scope

The review read the C06 source at `8ac4aa26e1939bff9b6022d47d95df497e0d47d1`.
The original `common153.py` SHA256 was
`080b79d4dde93f9db7792ae62e21db792c760fadd6bfd52842d2d3e164acbc17`;
the original `restore153.py` SHA256 was
`e02536e00b84c3bf0b4c44aea7fbe104d95be5cc70dc986db1399a87f99f2295`.
The complete-history BASE bundle and cumulative HEAD-minus-BASE bundle design
is sound. All three frozen152 theory-anchor commits were independently checked
as ancestors of BASE `1a0414365c985277c32caaab5b2f89bf5279d869`.

These changes affect backup and readback only. They do not change native
search, learning, scoring, engine routing, scientific plans or existing raw
observations. Implementation was held in scratch until the canonical C06
scientific jobs completed, to preserve source bindings during execution.

## Concrete gaps and implementation

| Observed gap | Bounded correction |
| --- | --- |
| The original RUN manifest stored only path to digest. `copyfile` lost executable bits; the observed native binary mode was `0775`. | Each checkpoint now stores byte size, POSIX mode, original file type and any symlink target for every RUN file. Readback checks all sizes and digests and reapplies and verifies modes. |
| BASE153 contained an absolute historical Dropbox path. | Readback locates that bundle by basename under the supplied `--backup-dir`; `--scratch-dir` controls the isolated temporary root. BASE metadata and bundle identities are anchored in the stage manifest. |
| The supplied stage manifest was not checked against its publication receipt. | Readback verifies its SHA against PUBLICATION153 and reconciles stage, HEAD, tree, bundle, harness and data-path counts before materialization. |
| Restored data was under a generic `data` directory, unlike the driver's derived RUN path. | RUN is now restored as `repo.parent/quartz_origin153_demand_memory_run_20261204`. |
| Asset snapshots were copied as blobs without exercising their restoration mapping. | Readback joins every source mapping to the stage CAS map, checks the Git/RUN copies of ASSET_BACKUP153, and materializes each source into an isolated mirror with original byte content and mode. |
| A restore invocation otherwise needed to obtain its helper scripts from a repository. | Each checkpoint preserves small common153/restore153 bootstrap copies in `restore_tools/<head-prefix>/`, with their byte identities in the publication-bound manifest. |

No original absolute asset path is read during restoration. Original symlinks
are recorded as provenance and materialized as ordinary files containing their
verified referent bytes; no symlink is created. This deliberately avoids
following the two original Python symlinks outside the restored tree. It is
a byte-and-mode restoration with preserved symlink provenance, not a claim to
recreate the original operating-system link topology.

Git object-directory/alternates environment overrides are removed for the
isolated checkout. The new repository is checked for an alternates file.
Bootstrap files and CAS objects must resolve inside the supplied backup.

## C10 executable and model readback

After materialization, the copied native binary must match both its CAS digest
and the restored RELEASE153 binary digest, retain executable permission, and
exit cleanly after these bounded `--state152` protocol checks:

1. Open the terminal tic-tac-toe history `[0,3,1,4,2]`; request `reinvest153`
   with a deliberately absent model path. Require `native_terminal`, no chosen
   action or policy, zero evaluator calls, zero iterations and zero imported
   statistics. The native model-load policy must be `skipped_terminal`.
2. Open fresh tic-tac-toe and request `physical153` with physical cap 4 and the
   restored `learning153/models/tictactoe/1535101/R.bin`. Verify its SHA through
   the stage CAS map and the native path/byte/FNV identity; require root-inclusive
   evaluator accounting at most 4, logical limit 8, fresh statistics, no stale
   evaluator hit, an exact legal action and a conserved policy distribution.

These requests are recorded as restoration smoke work in READBACK-C10. They
create no game or scientific campaign row and are not added to the frozen
campaign's cost, learning or strength aggregates. Ordinary OS shared libraries
are ambient and explicitly outside the backup's environment-completeness claim.

## Validation status

Syntax, import, CLI forwarding, path rejection, publication identity rejection,
Git environment isolation, and a tiny local asset byte/mode/symlink-provenance
fixture were checked without a full restore or native probe. The C10 full
Git/CAS restoration and the copied-binary/model runtime checks remain pending
until the C10 checkpoint. A passing implementation smoke check is not a passing
C10 restoration result.

Checkpoints before this metadata change remain byte backups. The new restore
path explicitly refuses to certify their missing file-mode metadata. The next
checkpoint captures metadata for all then-current RUN files, not only new ones.

## Portable C10 invocation

Use the bootstrap copies named by `MANIFEST-C10.json`, with a Python interpreter
providing the standard library and an installed Git executable:

```bash
python3 /copied/backup/restore_tools/<C10-head-prefix>/restore153.py C10 \
  --backup-dir /copied/backup --scratch-dir /existing/scratch
```

The readback receipt is written to the supplied backup as `READBACK-C10.json`.
It distinguishes exact Git/CAS/asset restoration and the bounded native runtime
probe from unverified Dropbox cloud synchronization, complete OS/venv recovery,
external-engine execution from relocated paths, and full training reruns.
