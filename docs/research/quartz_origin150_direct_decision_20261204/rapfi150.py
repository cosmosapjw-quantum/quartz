from checkpoint150 import *
from metrics150 import load
from rapfi150_teacher import query_one
from collections import Counter

p = ROOT.parent / "quartz_external_engines_20261120/rapfi_release_250615/unpacked"
exe = p / "pbrain-rapfi-linux-clang-avx2"
fs = [exe, p / "config.toml", p / "model210901.bin", *p.glob("mix9svq*.bin.lz4")]
assert all(x.is_file() for x in fs)
locked = {str(x): sha(x) for x in fs}
rows, _ = load("test")
out = []
rules = {"gomoku15_free": 0, "gomoku15_std": 1, "gomoku15_renju": 4}
for r in rows:
    if r["lane"] not in rules or r["family"] not in tuple(
        read(D / "PLAN150.json")["test_seeds"][i] for i in (0, 4, 8)
    ):
        continue
    q = query_one(exe, p, r["history"], rules[r["lane"]], 200, hard_deadline_s=12)
    if q["status"] == "OK" and q["flat_action"] not in r["legal"]:
        q["status"] = "RULE_MISMATCH"
    q.update(
        lane=r["lane"], family=r["family"], history=r["history"], rule=rules[r["lane"]]
    )
    out.append(q)
    print(
        "RAPFI_EXTERNAL",
        r["lane"],
        r["family"],
        q["status"],
        q.get("flat_action"),
        flush=True,
    )
assert len(out) == 9
assert all(sha(x) == v for x, v in locked.items())
write(
    D / "RAPFI_EXTERNAL150.json",
    dict(
        locked=locked,
        rows=out,
        scope="actual 200ms standalone Rapfi alpha-beta recommendations with model load verification; not exact; no extra credit or label used in training",
    ),
)
print(Counter(x["status"] for x in out))
