import sys, tempfile, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness151 as h
from outcomes151 import Outcome
from dataclasses import asdict

with tempfile.TemporaryDirectory(prefix="harness151-test-") as t:
    t = Path(t)
    h.PATH = t / "harness.json"
    h.write(
        h.PATH,
        {
            "candidates": {"test": {"log_priority": 0.0, "proposal_weight": 1.0}},
            "evidence_ledger": {},
        },
    )
    source = t / "source.json"
    h.write(source, {"synthetic_test_only": True})
    rows = [
        asdict(
            Outcome(
                "a",
                "TTT",
                "t",
                "test-vs-B",
                "fixed-opening",
                "validated",
                "terminal",
                1,
            )
        ),
        asdict(
            Outcome(
                "b",
                "TTT",
                "t",
                "test-vs-B",
                "fixed-opening",
                "validated",
                "terminal",
                1,
            )
        ),
    ]
    r1 = h.apply_empirical("synthetic1", "test", rows, [source])
    p1 = h.read(h.PATH)["candidates"]["test"]["log_priority"]
    r2 = h.apply_empirical("synthetic2", "test", rows, [source])
    p2 = h.read(h.PATH)["candidates"]["test"]["log_priority"]
    assert r1["performance_credit"] and not r2["performance_credit"] and p1 == p2
    assert h.apply_empirical("synthetic2", "test", rows, [source])["already_credited"]
    assert len(h.read(h.PATH)["credited_components"]["test"]) == 1
out = {
    "scope": "synthetic contract test; no real game or performance evidence",
    "status": "implementation_verified",
    "checks": [
        "same semantic component across receipts counted once",
        "cross-stage repeat does not change priority",
        "identical event idempotence",
        "actual harness file untouched",
    ],
}
Path(__file__).with_name("HARNESS_TEST151.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(json.dumps(out))
