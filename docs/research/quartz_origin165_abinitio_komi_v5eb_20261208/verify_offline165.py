"""Portable Origin165 semantic replay (package root copy: verify_offline.py).

Never writes scientific state or runs production workflow. Checks the payload manifest, the historical anchors,
re-materializes MathHarness165 from the packaged events and the packaged Origin164 parents, checks that the stage
judgments are carried as metadata and agree with the published judgment log, checks the drift log, and runs the
finite harness unit tests.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
D = ROOT / "docs/research/quartz_origin165_abinitio_komi_v5eb_20261208"
P = ROOT / "docs/research/quartz_origin164_symmetry_regating_hetero_20261208"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [
        json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()
    ]


for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    digest, relative = line.split("  ", 1)
    if sha(ROOT / relative) != digest:
        raise SystemExit(f"FAIL manifest: {relative}")
print("PASS: payload SHA-256 manifest", flush=True)

drift = rows(D / "DRIFT165.jsonl")
anchors = drift[-1]["anchors"]
for a in anchors:
    assert sha(ROOT / "historical_anchors" / Path(a["path"]).name) == a["sha256"], a[
        "path"
    ]
print(
    f"PASS: {len(anchors)} original historical anchor blobs (last Origin165 drift record)",
    flush=True,
)

sys.dont_write_bytecode = True
sys.path.insert(0, str(D))
import harness165 as h

assert [r["stage"] for r in drift] == h.ORDER, (
    "drift log must hold the twenty stages in order"
)
assert all(
    r["protected_bytes"] is True and "unpromoted" in r["P2_status"] for r in drift
)
assert sha(P / "MATHHARNESS164.json") == h.PARENT_HARNESS_SHA
assert sha(P / "MUTATIONS164.json") == h.PARENT_MUTATIONS_SHA

registry = h.read(D / "MATHHARNESS165.json")
events = h.read(D / "EVENTS165.json")
result, mutation, summary = h.materialize(
    registry,
    h.read(P / "MATHHARNESS164.json"),
    h.read(P / "MUTATIONS164.json"),
    events,
    "C10",
)
assert result == registry
assert mutation == h.read(D / "MUTATIONS165.json")
saved = h.read(D / "HARNESS_SUMMARY165.json")
saved.pop("cost", None)
assert summary == saved
assert result["scheduling_drift165"] == h.read(D / "WEIGHT_TRANSITIONS165.json")
assert len(result["candidates"]) == 20 and len(mutation["entries"]) == 1251
assert (
    summary["original_P2_promoted"] is False
    and summary["judgments_enter_scores"] is False
)
logged = {
    "N165-" + r["stage"]: {k: str(r[k]).split(":")[0].strip() for k in h.JUDGMENT_CODES}
    for r in rows(D / "JUDGMENTS165.jsonl")
}
assert logged == result["stage_judgments165"]["per_candidate"], (
    "registry judgments differ from JUDGMENTS165.jsonl"
)
print(
    f"PASS: canonical C10 semantic replay, 20 candidates/1251 contexts/{len(result['evidence165'])} events/"
    f"{len(result['components165'])} raw components; judgments carried as metadata and equal to the judgment log; "
    f"20 drift records with P2 unpromoted",
    flush=True,
)
subprocess.run(
    [sys.executable, "-B", "-m", "unittest", "test_harness165", "-q"],
    cwd=D,
    check=True,
    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
)
print(
    "PASS: offline checks. No raw-data readback, new science or production replay is claimed.",
    flush=True,
)
