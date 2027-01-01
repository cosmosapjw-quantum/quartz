#!/usr/bin/env python3
"""One actual incremental C06 preseed attempt, with V1/V2 failure evidence retained."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
source = D / "bulk_preseed/bulk_preseed_c06_v3_156.py"
expected = "909b056e585d9c525a72df34a9799f1bef773093247a513dfaf74fc111adab0a"
assert __debug__ and hashlib.sha256(source.read_bytes()).hexdigest() == expected
log, dispatch = (
    OPS / "BULK_C06_PRESEED_V3_156.log",
    OPS / "BULK_C06_PRESEED_V3_DISPATCH156.json",
)
assert not log.exists() and not dispatch.exists()
command = [sys.executable, "-B", "-u", str(source), "--execute", "--quiescent"]
started = time.monotonic()
with log.open("x") as stream:
    result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
value = dict(
    exit_code=result.returncode,
    elapsed_wall_s=time.monotonic() - started,
    command=command,
    helper_sha256=expected,
    log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
    candidate_admitted=False,
    mirror_or_checkpoint_invoked=False,
)
if result.returncode == 0:
    final = json.loads(log.read_text().splitlines()[-1])
    assert (
        final["status"]
        == "unpublished_portable_staging_barrier_and_incremental_readback_verified"
    )
    receipt = Path(final["receipt"])
    value.update(
        result=final, receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()
    )
with dispatch.open("x") as stream:
    json.dump(value, stream, indent=2, sort_keys=True)
    stream.write("\n")
print(json.dumps(value), flush=True)
raise SystemExit(result.returncode)
