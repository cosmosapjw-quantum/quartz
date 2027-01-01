#!/usr/bin/env python3
"""Derive harness162.py from harness161.py: identifiers 161 -> 162, 160 -> 161, 159 -> 160, parent SHAs
(final161 MATHHARNESS161/MUTATIONS161), context accounting 1,171 + 20 = 1,191; the Origin162 units and direct
consumers are then set by hand (C10)."""

import hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
SRC = D.parent / "quartz_origin161_distill_deploy_20261207" / "harness161.py"
OLD_PARENT = (
    "7c29b42a93f366e417f6e55143d3292efff25e582cd19cc42d15271664534e5b",
    "a6344c0d40a46216c0dbc24c88e882150b9709ecfaeff31e5016969e25e9857b",
)
NEW_PARENT = (
    "c66359e5b7dbdb3a31e3b3c43227ba51a445d75de8c2dd85426ab8be47108d57",
    "109a7f514dd76a3ba0156ff767d6354b5c9b3f03f724979ec9b1b077a868828a",
)

text = SRC.read_text()
for old, new in zip(OLD_PARENT, NEW_PARENT):
    assert text.count(old) == 1
    text = text.replace(old, "@@SHA" + new + "@@")
text = (
    text.replace("161", "@@ONE62@@")
    .replace("160", "161")
    .replace("159", "160")
    .replace("158", "159")
    .replace("@@ONE62@@", "162")
)
text = text.replace("@@SHA", "").replace("@@", "")
old_count = (
    "dict(inherited161=1151, final161_candidates_added=20, retained162_contexts=1171)"
)
assert text.count(old_count) == 1
text = text.replace(
    old_count,
    "dict(inherited161=1171, final161_candidates_added=20, retained162_contexts=1191)",
)
for sha in NEW_PARENT:
    assert text.count(sha) == 1
(D / "harness162.py").write_text(text)
print(
    "HARNESS162_DERIVED",
    hashlib.sha256(SRC.read_bytes()).hexdigest()[:16],
    hashlib.sha256(text.encode()).hexdigest()[:16],
)
