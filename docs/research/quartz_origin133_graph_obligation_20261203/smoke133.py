from experiment133 import *
import torch

torch.set_num_threads(1)
out = []
for a, b0 in plan["pairs"]:
    ss = {a: Side(a), b0: Side(b0)}
    try:
        g = game(ss, plan["panels"]["dev"][0]["moves"], a, a, 32)
        out.append(dict(pair=[a, b0], game=g))
    finally:
        for x in ss.values():
            x.close()
ss = {"D0": Side("D"), "D1": Side("D")}
try:
    out.append(
        dict(
            pair=["D", "D"],
            game=game(ss, plan["panels"]["shadow"][0]["moves"], "D0", "D0", 32),
        )
    )
finally:
    for x in ss.values():
        x.close()
write(RUN / "SMOKE133.json", out)
print("SMOKE133 PASS", len(out), flush=True)
