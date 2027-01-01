from checkpoint118 import *
import experiment118 as ex, tail118 as tail
from math118 import solve_goal
from collections import Counter

assert git("log", "-1", "--format=%s").startswith("research(origin118 C05)")
# Recompute historical work using the actual admission rule, preserving original R08 evidence.
ct = Counter()
seen = set()
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN117 / (split + "117.jsonl")
    for l in f.open():
        r = json.loads(l)
        a = sum(1 << i for i in r["opening"]["moves"][::2])
        b = sum(1 << i for i in r["opening"]["moves"][1::2])
        d = ((r["arms"]["B"].get("meta") or {}).get("reinvest114") or {}).get(
            "decision117"
        )
        for z in (d or {}).get("proofs", []):
            m = z["move_idx"]
            key = (a, b, m)
            if key in seen:
                continue
            seen.add(key)
            ct["branches"] += 1
            ct["old_cert"] += z["value"] is not None
            for g in (-1, 1):
                v, c = solve_goal(b, a | (1 << m), g)
                ct["verify" if g == -1 else "refute"] += v is not None
                ct["verify_queries" if g == -1 else "refute_queries"] += c.get(
                    "queries", 0
                )
                ct["forced_skips"] += c.get("forced_skips", 0)
old = read(D / "HISTORICAL118.json")["counts"]
assert all(ct[k] == old[k] for k in old if k != "forced_skips")
write(
    D / "HISTORICAL_CORRECTED118.json",
    dict(
        counts=dict(ct),
        prior=old,
        scope="reference admission bug fixed; no certificate/query change",
    ),
)
print("CORRECTED_HISTORICAL", dict(ct), flush=True)
s = tail.run("causaldev")
w = read(D / "MATHHARNESS118.json")
w["seq118_proposal"]["dev"] = s
write(D / "MATHHARNESS118.json", w)
credit(
    "118:dev:" + s["source_sha"], {a: s["pairs"][a + "__B"]["mean"] for a in "VRX"}, 24
)
f = md(
    "C06.md",
    """Actual dev was interrupted at seventh root by reference forced-skip counter mismatch: native64 queries/skips42, Python64 queries/skips84 for the same R branch, both UNKNOWN. Cause reference allowed bookkeeping expansion after exhausted cap. Repair adds admission check before expansion, no Rust change and no value/query change in prior historical recomputation. Preserve interrupted raw and log; corrected historical work in separate JSON. Re-run 24 development roots, five native policies, two actual opponents, strict turn parity and independent proof/value/work/readout replay. No outcome-based changes to algorithms or panel.""",
)
commit(
    "C06",
    "Repair reference work accounting and execute paired development",
    [
        f,
        D / "math118.py",
        D / "repair118.py",
        D / "HISTORICAL_CORRECTED118.json",
        D / "SUMMARY_CAUSALDEV118.json",
    ],
)
print("DEV118", json.dumps(s), flush=True)
