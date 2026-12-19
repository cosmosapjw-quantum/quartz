#!/usr/bin/env python3
"""C02: resolve every callgraph_spec.tsv row to file:line in the named commit (S = research HEAD,
opt = a1fdf4e1) with git grep -F, so the call graph is checkable. Usage: c02_callgraph.py NODE_DIR"""
import csv
import subprocess as sp
import sys
from pathlib import Path

S = Path.home() / "quantum/research/quartz_v12_convergence_20261215"
REFS = {"S": sp.run(["git", "rev-parse", "HEAD"], cwd=S, capture_output=True, text=True, check=True).stdout.strip(),
        "opt": "a1fdf4e1a1fdf4e1"[:8]}


def locate(ref, path, pattern):
    r = sp.run(["git", "grep", "-n", "-F", pattern, REFS[ref], "--", path], cwd=S, capture_output=True, text=True)
    lines = [l.split(":", 3) for l in r.stdout.splitlines()]
    return [int(x[2]) for x in lines if len(x) >= 3]


def main():
    node = Path(sys.argv[1])
    rows = list(csv.DictReader((node / "callgraph_spec.tsv").open(), delimiter="\t", quoting=csv.QUOTE_NONE))
    out = []
    missing = []
    for r in rows:
        hits = locate(r["ref"], r["file"], r["pattern"])
        if not hits:
            missing.append(r["step"])
        out.append({**r, "commit": REFS[r["ref"]], "lines": ",".join(map(str, hits[:3]))})
    with (node / "callgraph.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writeheader()
        w.writerows(out)
    print({"rows": len(out), "unresolved_steps": missing})
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
