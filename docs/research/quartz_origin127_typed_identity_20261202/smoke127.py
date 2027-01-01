from checkpoint127 import *
import experiment127 as ex, runner127 as r


def run():
    r.setup()
    p = read(D / "PLAN127.json")
    op = read(p["panels"]["dev"]["path"])["openings"][0]
    import numpy as np

    h = op["moves"]
    b = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(h):
        b[m] = 1 if i % 2 == 0 else -1
    out = {}
    for a in ex.ARMS + ("G", "V"):
        s = r.Side127(a, "X1")
        try:
            s.reset()
            z = s.step(b, 1, h)
            r.verify_tt(z, h, a)
            assert z["best"] in np.flatnonzero(b == 0)
            assert (
                r.raw(z["memo126"]["events"][0]) == r.expected_root(h, a)
                if z["memo126"]["events"]
                else True
            )
            out[a] = z
        finally:
            s.close()
    write(RUN / "SMOKE127.json", dict(opening=op, arms=out))
    print("native typed smoke PASS")


if __name__ == "__main__":
    run()
