from checkpoint127 import *
import experiment127 as ex
import numpy as np, torch


def run():
    torch.set_num_threads(1)
    ex.b.RUST_BINARY = str(ex.OLD if sys.argv[1] == "old" else ex.NEW)
    ex.b.MODELS["X1"] = (str(ex.EV), sha(ex.EV))
    p = read(D / "PLAN127.json")
    h = read(p["panels"]["dev"]["path"])["openings"][0]["moves"]
    b = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(h):
        b[m] = 1 if i % 2 == 0 else -1
    s = ex.b.Side(ex.SPECS["V"], "X1")
    try:
        z = s.move(b, 1, state_meta={"moves126": h, "tt127": 2})
        r = (z.get("meta") or {}).get("tt127")
        assert r and r["mode"] == 2 and r["bound_nodes"] > 0, (
            "missing typed TT127 receipt"
        )
    finally:
        s.close()


if __name__ == "__main__":
    run()
