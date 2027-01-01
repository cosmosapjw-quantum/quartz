from checkpoint129 import *
import experiment129 as ex
import numpy as np

ex.setup(binary=ex.OLD if sys.argv[1] == "old" else ex.NEW)
h = read(D / "OPEN_DEV129.json")["openings"][0]["moves"]
b = np.zeros(49, dtype=np.int8)
for i, m in enumerate(h):
    b[m] = 1 if i % 2 == 0 else -1
s = ex.b.Side("W124_t1@32", "X1")
try:
    z = s.move(
        b,
        1,
        state_meta=dict(
            moves126=h,
            tt127=2,
            resident128=0,
            reset128=True,
            budget128=64,
            model128=sha(ex.EV),
            contraction129=1,
            audit129=True,
        ),
    )
    r = (z.get("meta") or {}).get("resident128") or {}
    c = r.get("contraction129")
    assert c and c["mode"] == 1 and c["walks"] > 0, (
        "missing graph contraction129 receipt"
    )
    assert c["digest"] and z["rows"] == z["ec"] == r["calls"]
finally:
    s.close()
