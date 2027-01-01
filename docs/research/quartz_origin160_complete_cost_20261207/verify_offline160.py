"""Portable Origin160 semantic replay (package root copy: verify_offline.py).

Never writes scientific state or runs production workflow. Checks the payload manifest,
the historical anchors, re-materializes MathHarness160 from the packaged events and the
packaged Origin159 parents, and runs the finite harness unit tests.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
D = ROOT / "docs/research/quartz_origin160_complete_cost_20261207"
P = ROOT / "docs/research/quartz_origin159_compact_search_20261207"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    digest, relative = line.split("  ", 1)
    if sha(ROOT / relative) != digest:
        raise SystemExit(f"FAIL manifest: {relative}")
print("PASS: payload SHA-256 manifest", flush=True)
anchors = json.loads((D / "DRIFT160.jsonl").read_text().splitlines()[-1])["anchors"]
for a in anchors:
    assert sha(ROOT / "historical_anchors" / Path(a["path"]).name) == a["sha256"], a[
        "path"
    ]
print(
    f"PASS: {len(anchors)} original historical anchor blobs (last Origin160 drift record)",
    flush=True,
)
sys.dont_write_bytecode = True
sys.path.insert(0, str(D))
import harness160 as h

assert sha(P / "MATHHARNESS159.json") == h.PARENT_HARNESS_SHA
assert sha(P / "MUTATIONS159.json") == h.PARENT_MUTATIONS_SHA
registry = h.read(D / "MATHHARNESS160.json")
events = h.read(D / "EVENTS160.json")
result, mutation, summary = h.materialize(
    registry,
    h.read(P / "MATHHARNESS159.json"),
    h.read(P / "MUTATIONS159.json"),
    events,
    "C10",
)
assert result == registry
assert mutation == h.read(D / "MUTATIONS160.json")
saved = h.read(D / "HARNESS_SUMMARY160.json")
saved.pop("cost", None)
assert summary == saved
assert result["scheduling_drift160"] == h.read(D / "WEIGHT_TRANSITIONS160.json")
assert len(result["candidates"]) == 20 and len(mutation["entries"]) == 1151
assert summary["original_P2_promoted"] is False
print(
    f"PASS: canonical C10 semantic replay, 20 candidates/1151 contexts/{len(result['evidence160'])} events/"
    f"{len(result['components160'])} raw components",
    flush=True,
)
subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "test_harness160", "-q"],
    cwd=D,
    check=True,
    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
)
print(
    "PASS: offline checks. No raw-data readback, new science or production replay is claimed.",
    flush=True,
)
