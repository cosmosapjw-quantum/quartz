from checkpoint128 import *
import experiment128 as ex, runner128 as r


def run():
    ex.setup()
    op = read(D / "OPEN_DEV128.json")["openings"][0]
    out = {}
    for a, b in (("E", "F"), ("C", "R"), ("A", "L")):
        sides = {"X": r.Side(a, "X1"), "Y": r.Side(b, "X1")}
        try:
            gs = [r.play(sides, op, c) for c in (True, False)]
            for g in gs:
                r.verify_game(g, a, b)
            r.pair(*gs, a, b)
            out[a + "__" + b] = gs
        finally:
            for s in sides.values():
                s.close()
    write(RUN / "SMOKE128.json", out)
    print("SMOKE128 PASS")


if __name__ == "__main__":
    run()
