"""Compile and compare both Rust writer methods on the same 12 logged inputs per lane."""

import json, gzip, subprocess, statistics
from common169 import *

deps = RUN / "buffer_target/release/deps"
(rlib,) = deps.glob("libserde_json-*.rlib")
exe = RUN / "wire169"
subprocess.run(
    [
        "rustc",
        "--edition=2021",
        "-O",
        D / "wire169.rs",
        "--extern",
        "serde_json=" + str(rlib),
        "-L",
        "dependency=" + str(deps),
        "-o",
        exe,
    ],
    check=True,
)
requests = []
for lane in FAMILY:
    with gzip.open(RUN / f"p0_{lane}_tfix.jsonl.gz") as f:
        states = [json.loads(next(f)) for _ in range(12)]
    rows = [
        {k: s[k] for k in ("lane", "player", "ply", "legal", "n_actions", "planes")}
        for s in states
    ]
    requests.append(json.dumps(dict(cmd="eval_batch", items=rows)))
rows = [
    json.loads(l)
    for l in subprocess.check_output(
        [exe], input=("\n".join(requests) + "\n").encode(), timeout=180
    ).splitlines()
]
assert len(rows) == len(FAMILY)
for r in rows:
    r["median_ms"] = [statistics.median(r[k]) for k in ("fragmented_ms", "packed_ms")]
    print(r["lane"], r["bytes"], r["median_ms"], flush=True)
(D / "wire.json").write_text(json.dumps(rows, indent=2) + "\n")
