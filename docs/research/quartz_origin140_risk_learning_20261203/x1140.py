from checkpoint140 import *

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin138_heterogeneous_metacontrol_20261203")
)
import os, collections as C, random, statistics
import reference138 as ref

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin137_memory_metacontrol_20261203")
)
import experiment137 as x

x.ref = ref
x.e.ref133 = ref
x.NEW = RUN / "mcts_demo140"
x.RUN = RUN
x.e.RUN = RUN
P = read(
    ROOT
    / "docs/research/quartz_origin138_heterogeneous_metacontrol_20261203/PLAN138.json"
)
assert sha(P["model"]) == P["model_sha"]
os.environ.pop("QUARTZ_NO_BUY138_FROM_PLY", None)
arms = ["N", "F10", "L10", "M0300", "T137", "Z138"]


def side(a, spec="", no_buy=None):
    if no_buy is not None:
        os.environ["QUARTZ_NO_BUY138_FROM_PLY"] = str(no_buy)
    else:
        os.environ.pop("QUARTZ_NO_BUY138_FROM_PLY", None)
    return x.Side(a, spec)


def fixture():
    ss = {a: side(a) for a in arms}
    cont = side("N")
    rows = []
    try:
        for h, b in (
            ([20, 43, 2, 24, 26, 11], 32),
            ([39, 23, 27, 47], 64),
            ([21, 4, 1, 16, 22, 19], 32),
        ):
            rr = {a: x.fresh(s, h, b) for a, s in ss.items()}
            roll = {
                m: x.continuation(cont, h, m)
                for m in sorted({z["best"] for z, c in rr.values()})
            }
            out = {
                a: x.outcome(z, c, roll[z["best"]]["wdl"], b)
                for a, (z, c) in rr.items()
            }
            assert out["Z138"]["nn"] == 5
            rows.append(
                dict(h=h, budget=b, results=rr, continuations=roll, outcomes=out)
            )
            print(
                "Z138_FIXTURE",
                h,
                [(a, v["nn"], v["paid"], v["move"], v["wdl"]) for a, v in out.items()],
                flush=True,
            )
    finally:
        for s in [*ss.values(), cont]:
            s.close()
    write(RUN / "x1_leaf140.json", rows)
    h = [3, 39, 17, 15, 10, 24]
    start = h[:4]
    specs = {
        "Mretain": ("", False),
        "Mreset": ("", True),
        "Mall": ("6:all", False),
        "Mprobe": ("6:probe", False),
        "Mnonprobe": ("6:nonprobe", False),
        "Mdrop1": ("6:drop:4326408:549772623872:1", False),
        "Mdrop2": ("6:drop:33686536:549772623872:1", False),
    }
    rr = {}
    for a, (spec, reset) in specs.items():
        s = side("M0300", spec, 6)
        try:
            z, c = x.fresh(s, start, 32)
            if reset:
                s.reset_game()
            s.variant = "N"
            zz, cc = s.step(h, 32)
            assert cc.get("extra_queries", 0) == cc.get("logical133", 0) == 0
            rr[a] = dict(spec=spec, reset=reset, first=[z, c], second=[zz, cc])
        finally:
            s.close()
    os.environ.pop("QUARTZ_NO_BUY138_FROM_PLY", None)
    assert rr["Mretain"]["second"][0]["ec"] == 5
    assert x.behavior(rr["Mreset"]["second"][0]) == x.behavior(rr["Mall"]["second"][0])
    write(RUN / "x1_memory140.json", dict(h=h, start=start, budget=32, results=rr))
    print(
        "DIRECT_MEMORY",
        [
            (
                a,
                z["first"][0]["ec"],
                z["second"][0]["ec"],
                z["first"][1].get("extra_queries", 0),
                z["second"][1].get("extra_queries", 0),
            )
            for a, z in rr.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    fixture()
