#!/usr/bin/env python3
"""Write attempt-K/NODE/receipt.json: the node fields given as JSON on stdin, plus the SHA-256 of every
file in the node directory (except the receipt), the environment, and the commit/tree of the research
branch. Home-directory paths are written as "~/...".   make_receipt.py NODE ATTEMPT < fields.json"""
import hashlib
import json
import subprocess as sp
import sys
import time
from pathlib import Path

HOME = str(Path.home())
Q = Path(HOME) / "quantum/research"
S = Q / "quartz_v12_convergence_20261215"
RUN = Q / "quartz_v12_convergence_20261215_run"


def clean(o):
    if isinstance(o, str):
        return o.replace(HOME, "~")
    if isinstance(o, list):
        return [clean(x) for x in o]
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    return o


def sh(cmd, cwd=None):
    return sp.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True).stdout.strip()


node, attempt = sys.argv[1], int(sys.argv[2])
d = RUN / f"attempt-{attempt}" / node
fields = json.load(sys.stdin)
outs = {}
for p in sorted(d.rglob("*")):
    if p.is_file() and p.name != "receipt.json":
        outs[str(p.relative_to(d))] = hashlib.sha256(p.read_bytes()).hexdigest()
rec = {
    "schema": "quartz_v12conv_node_receipt/1", "run": "v12conv", "node": node, "attempt": attempt,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "research_branch": "research/quartz-v1.2-convergence-20261215",
    "research_commit": sh("git rev-parse HEAD", S), "research_tree": sh("git rev-parse 'HEAD^{tree}'", S),
    "research_dirty": bool(sh("git status --porcelain --untracked-files=no", S)),
    "environment": {"rustc": sh("rustc -V", S), "load": open("/proc/loadavg").read().split()[:3],
                    "gpu": sh("nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader")},
}
rec.update(fields)
rec["outputs_sha256"] = outs
(d / "receipt.json").write_text(json.dumps(clean(rec), indent=1, ensure_ascii=False) + "\n")
print(json.dumps({"receipt": str(d / "receipt.json").replace(HOME, "~"), "files": len(outs)}))
