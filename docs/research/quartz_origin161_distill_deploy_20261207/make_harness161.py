#!/usr/bin/env python3
"""Derive harness161.py from harness160.py: identifiers 160 -> 161, parent 159 -> 160, parent SHAs, context
accounting 1,151 + 20 = 1,171; the Origin161 units and consumers are then edited by hand (see C10)."""

import hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
SRC = D.parent / "quartz_origin160_complete_cost_20261207" / "harness160.py"
OLD_PARENT = (
    "4804849cd0eed76c962db209a7a3a104fca7a6fc6386ffb358348bb0fd39c4a3",
    "31c8187072d4a049a78efe8900ac636d1ec9564dff9d938f27b85ef4a65c39d5",
)
NEW_PARENT = (
    "7c29b42a93f366e417f6e55143d3292efff25e582cd19cc42d15271664534e5b",
    "a6344c0d40a46216c0dbc24c88e882150b9709ecfaeff31e5016969e25e9857b",
)

text = SRC.read_text()
for old, new in zip(OLD_PARENT, NEW_PARENT):
    assert text.count(old) == 1
    text = text.replace(old, "@@SHA" + new + "@@")
text = (
    text.replace("160", "@@ONE61@@")
    .replace("159", "160")
    .replace("158", "159")
    .replace("@@ONE61@@", "161")
)
text = text.replace("@@SHA", "").replace("@@", "")
text = text.replace(
    "dict(inherited160=1131, final160_candidates_added=20, retained161_contexts=1151)",
    "dict(inherited160=1151, final160_candidates_added=20, retained161_contexts=1171)",
)
assert "retained161_contexts=1171" in text
(D / "harness161.py").write_text(text)
print(
    "HARNESS161_DERIVED",
    hashlib.sha256(SRC.read_bytes()).hexdigest()[:16],
    hashlib.sha256(text.encode()).hexdigest()[:16],
)
