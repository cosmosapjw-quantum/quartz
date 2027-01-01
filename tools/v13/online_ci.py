"""Verify baseline diagnostic attribution in a complete checkout. Never edit evidence."""

from pathlib import Path
import ast
import re
import json
import subprocess
import sys
from .dev_replay import DEV, require, digest, fingerprint

ANCHOR = "1491dfb60cd4d8b152d543e4cfff255566da3cc7"
ARCHIVE = "docs/research/quartz_origin139_priced_learning_20261203/audit139.py"


def classify(log):
    debt = []
    errors = []
    for line in log.splitlines():
        match = re.fullmatch(r"error: Failed to parse (.*?):\d+:\d+: .*", line)
        if match:
            errors.append(match[1])
        elif line.startswith("Would reformat: "):
            debt.append(line.removeprefix("Would reformat: "))
        else:
            require(
                re.fullmatch(
                    r"\d+ files? would be reformatted(, \d+ files? already formatted)?",
                    line,
                ),
                "unrecognized line",
            )
    require(
        all(
            x and not Path(x).is_absolute() and ".." not in Path(x).parts
            for x in errors + debt
        ),
        "path",
    )
    return sorted(debt), sorted(errors)


def check_syntax(raw):
    key = b';match=q["best_debug"]'
    require(raw.count(key) == 1, "unexpected syntax")
    copy = raw.replace(key, b'\n   match=q["best_debug"]')
    require(ast.dump(ast.parse(raw)) == ast.dump(ast.parse(copy)), "AST changed")
    return True


def analyze(root, log):
    debt, errors = classify(log.read_text())
    require(
        errors == [ARCHIVE] and len(set(debt)) == len(debt) == 1486, "baseline changed"
    )
    checkout = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    require(checkout == ANCHOR, "anchor")
    items = [(f, digest(root / f)) for f in sorted(debt + errors)]
    require(
        all(
            not p.startswith(("tools/v13/online_", "tests/test_v13_online_"))
            for p in debt + errors
        ),
        "new debt",
    )
    raw = (root / ARCHIVE).read_bytes()
    return dict(
        **DEV,
        anchor=ANCHOR,
        source=digest(Path(__file__)),
        ruff=subprocess.check_output(
            [sys.executable, "-m", "ruff", "--version"], text=True
        ).strip(),
        debt=len(debt),
        errors=errors,
        files=fingerprint(items),
        archive_sha=digest(root / ARCHIVE),
        same_ast=check_syntax(raw),
        original_format_gate="FAIL",
        global_release=False,
    )


if __name__ == "__main__":
    print(json.dumps(analyze(*map(Path, sys.argv[1:])), indent=2))
