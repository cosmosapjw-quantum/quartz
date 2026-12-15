#!/usr/bin/env python3
"""R09: every mapping row has a function, an input time, a test, a consumer and a removal
experiment (or 'n/a' for primitive quantities with no alternative), and every fixture it names
exists in R06/fixtures_r06.json. Usage: r09_check.py RUN_ATTEMPT_DIR"""
import csv
import json
import re
import sys
from pathlib import Path

base = Path(sys.argv[1])
rows = list(csv.DictReader((base / "R09/mapping.tsv").open(), delimiter="\t"))
fx = json.loads((base / "R06/fixtures_r06.json").read_text())
fixture_ids = {c["id"] for k, v in fx.items() if isinstance(v, list) for c in v}
need = ["function", "input_time", "test", "consumer", "removal_experiment", "unit", "rust_type", "fallback", "instrumentation"]
primitive = {"M01", "M02", "M04", "M07", "M10", "M12", "M13", "M14", "M15", "M17"}
problems = []
for r in rows:
    for k in need:
        if not (r.get(k) or "").strip():
            problems.append((r["id"], f"empty {k}"))
    if r["removal_experiment"].strip().startswith("n/a") and r["id"] not in primitive:
        problems.append((r["id"], "n/a removal experiment on a non-primitive quantity"))
    for name in re.findall(r"fixtures? ([a-z_]+(?:, [a-z_]+)*)", r["test"]):
        for f in name.split(", "):
            if f not in fixture_ids:
                problems.append((r["id"], f"unknown fixture {f}"))
out = {"rows": len(rows), "problems": problems, "fixtures_known": sorted(fixture_ids)}
print(json.dumps(out, indent=1))
sys.exit(1 if problems else 0)
