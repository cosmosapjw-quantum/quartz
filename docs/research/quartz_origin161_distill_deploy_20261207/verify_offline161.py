"""Portable Origin161 semantic replay (package root copy: verify_offline.py).

Never writes scientific state or runs production workflow. Checks the payload manifest, the historical anchors,
re-materializes MathHarness161 from the packaged events and the packaged Origin160 parents, checks that the
stage judgments are carried as metadata, and runs the finite harness unit tests.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
D = ROOT / "docs/research/quartz_origin161_distill_deploy_20261207"
P = ROOT / "docs/research/quartz_origin160_complete_cost_20261207"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    digest, relative = line.split("  ", 1)
    if sha(ROOT / relative) != digest:
        raise SystemExit(f"FAIL manifest: {relative}")
print("PASS: payload SHA-256 manifest", flush=True)
anchors = json.loads((D / "DRIFT161.jsonl").read_text().splitlines()[-1])["anchors"]
for a in anchors:
    assert sha(ROOT / "historical_anchors" / Path(a["path"]).name) == a["sha256"], a[
        "path"
    ]
print(
    f"PASS: {len(anchors)} original historical anchor blobs (last Origin161 drift record)",
    flush=True,
)
sys.dont_write_bytecode = True
sys.path.insert(0, str(D))
import harness161 as h

assert sha(P / "MATHHARNESS160.json") == h.PARENT_HARNESS_SHA
assert sha(P / "MUTATIONS160.json") == h.PARENT_MUTATIONS_SHA
registry = h.read(D / "MATHHARNESS161.json")
events = h.read(D / "EVENTS161.json")
result, mutation, summary = h.materialize(
    registry,
    h.read(P / "MATHHARNESS160.json"),
    h.read(P / "MUTATIONS160.json"),
    events,
    "C10",
)
assert result == registry
assert mutation == h.read(D / "MUTATIONS161.json")
saved = h.read(D / "HARNESS_SUMMARY161.json")
saved.pop("cost", None)
assert summary == saved
assert result["scheduling_drift161"] == h.read(D / "WEIGHT_TRANSITIONS161.json")
assert len(result["candidates"]) == 20 and len(mutation["entries"]) == 1171
assert (
    summary["original_P2_promoted"] is False
    and summary["judgments_enter_scores"] is False
)
assert all("judgment" in c for c in result["candidates"].values())
print(
    f"PASS: canonical C10 semantic replay, 20 candidates/1171 contexts/{len(result['evidence161'])} events/"
    f"{len(result['components161'])} raw components; judgments carried as metadata",
    flush=True,
)
subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "test_harness161", "-q"],
    cwd=D,
    check=True,
    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
)
print(
    "PASS: offline checks. No raw-data readback, new science or production replay is claimed.",
    flush=True,
)
