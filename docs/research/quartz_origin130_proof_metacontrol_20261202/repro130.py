from experiment130 import *


def semantic(z):
    r = z["meta"]["resident128"]
    if r["certificate"]:
        return (z["best"], z["ec"], z["it"], r["key"], True)
    p = r["proof130"].copy()
    p.pop("loop_ns")
    return (z["best"], z["ec"], z["it"], r["key"], r["steps"], r["end"], p)


import torch

torch.set_num_threads(1)
old = read(RUN / "TIMING130.json")
rows = []
ss = {x: Side(x) for x in plan["arms"]}
try:
    for i in range(0, len(old), 3):
        for v in reversed(old[i : i + 3]):
            z, ct = ss[v["arm"]].step(v["h"], v["budget"])
            assert semantic(z) == semantic(v["result"]), (v["h"], v["arm"], v["budget"])
            rows.append(
                dict(arm=v["arm"], h=v["h"], budget=v["budget"], ct=ct, result=z)
            )
finally:
    for s in ss.values():
        s.close()
write(RUN / "REPRO130.json", rows)
totals = {}
for budget in (16, 32, 64):
    totals[str(budget)] = {}
    for x in ss:
        c = C.Counter()
        for r in rows:
            if r["budget"] == budget and r["arm"] == x:
                c.update(r["ct"])
        totals[str(budget)][x] = c
write(D / "REPRO_SUMMARY130.json", dict(matches=len(rows), totals=totals))
print("REPRO130 matched", len(rows), flush=True)
