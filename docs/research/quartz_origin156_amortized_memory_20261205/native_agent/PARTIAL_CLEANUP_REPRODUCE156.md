# Reproduce the two historical deletion-failure fixtures

The original checker ran in the local `origin156_build` layout against source
SHA `4431b5f116b2f8d61d72fc3dcf07fd88c6a682da5d01a49def87bc0012bacad7`.
It deliberately pins that version. The delivered V2-authority consumer is
`6a0691c787fd1b357156938d650e4f17398acc8b0741bd3c02bbcb5897a37fbe`;
`PARTIAL_CLEANUP_V2_AUTHORITY_REVIEW156.json` records that its deletion/exception
AST is identical. Neither fixture executes the full production preflight.

The following reconstructs the original fixture layout in a new temporary
directory. It uses the archived old source as test input and does not replace
the current consumer or operate on any production backup.

```bash
QUARTZ156_DOCS=/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/docs/research/quartz_origin156_amortized_memory_20261205
QUARTZ156_FIXTURE=$(mktemp -d -t quartz156-partial-fixture-XXXXXXXX)
mkdir -p "$QUARTZ156_FIXTURE/storage_agent/archive_cleanup" "$QUARTZ156_FIXTURE/native_agent"
cp "$QUARTZ156_DOCS/hot_backup156.py" "$QUARTZ156_FIXTURE/storage_agent/"
cp "$QUARTZ156_DOCS/cleanup_hot_backup156.py" "$QUARTZ156_FIXTURE/storage_agent/"
cp "$QUARTZ156_DOCS/archive_cleanup/cleanup_readiness_archive156.py" "$QUARTZ156_FIXTURE/storage_agent/archive_cleanup/"
cp "$QUARTZ156_DOCS/native_agent/check_partial_cleanup_failure156.py" "$QUARTZ156_FIXTURE/native_agent/"
cp "$QUARTZ156_DOCS/native_agent/partial_cleanup_history/cleanup_interrupted_partial156_4431b5.py" "$QUARTZ156_FIXTURE/cleanup_interrupted_partial156.py"
python3 -B "$QUARTZ156_FIXTURE/native_agent/check_partial_cleanup_failure156.py"
```

The checker injects failure after an actual temporary-file unlink at the parent
directory fsync boundary, and at the external AFTER-copy boundary. Each case
requires a durable local failure receipt reporting the actual removal, unchanged
canonical bytes/stat, identical BEFORE copies, and propagation of the error.
The new receipt stays under the temporary fixture directory. These commands are
reproduction instructions; their presence is not an additional recorded run.
