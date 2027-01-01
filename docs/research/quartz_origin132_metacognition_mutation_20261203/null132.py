from fit132 import *

rs = read(D / "PANEL132.json")["rows"]
x, fs = rows("calibration")
t0, train = rows("train")
# Per-family prevalence pooled across action signs for a stronger no-feature baseline.
fc = defaultdict(Counter)
for r in t0:
    for i, o in enumerate(r["obs"]):
        goal = -1 if i % 2 == 0 else 1
        fc[r["family"]]["n"] += 1
        fc[r["family"]]["hit"] += o[:2] == [goal, goal]
p = sum(c["hit"] / c["n"] for c in fc.values()) / len(fc)
out = defaultdict(Counter)
for r in x:
    if pm.support([z for z in rs if z["feature"] == r["feature"]]) < 4:
        continue
    for i, o in enumerate(r["obs"]):
        goal = -1 if i % 2 == 0 else 1
        y = o[:2] == [goal, goal]
        c = out[r["family"]]
        c["n"] += 1
        c["zero_brier"] += y
        c["prevalence_brier"] += (p - y) ** 2
z = dict(
    train_prevalence=p,
    train_context_families=len(fc),
    calibration_context_families=len(out),
    family_balanced={
        k: sum(c[k] / c["n"] for c in out.values()) / len(out)
        for k in ("zero_brier", "prevalence_brier")
    },
)
write(D / "NULL132.json", z)
print(json.dumps(z), flush=True)
