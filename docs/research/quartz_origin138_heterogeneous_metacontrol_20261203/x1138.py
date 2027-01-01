from checkpoint138 import *
import os, collections as C, random, statistics
import reference138 as ref

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin137_memory_metacontrol_20261203")
)
import experiment137 as x

x.ref = ref
x.e.ref133 = ref
x.NEW = RUN / "mcts_demo138"
x.RUN = RUN
x.e.RUN = RUN
P = read(D / "PLAN138.json")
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
    write(RUN / "x1_leaf138.json", rows)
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
    write(RUN / "x1_memory138.json", dict(h=h, start=start, budget=32, results=rr))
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


def plan():
    sys.path.insert(
        0, str(ROOT / "docs/research/quartz_origin135_priced_metacontrol_20261203")
    )
    from calibrate135 import family

    seen = set()

    def ingest(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if (
                    k in ("moves", "start", "history")
                    and isinstance(x, list)
                    and len(x) == 4
                    and all(type(m) == int and 0 <= m < 49 for m in x)
                    and len(set(x)) == 4
                ):
                    seen.add(family(x))
                elif k in (
                    "openings",
                    "panels",
                    "dev",
                    "arena",
                    "timing",
                    "transfer",
                    "train",
                    "calibration",
                    "heldout",
                    "shadow",
                    "holdout",
                ):
                    ingest(x)
        elif isinstance(v, list):
            for x in v:
                ingest(x)

    for p in (ROOT / "docs/research").glob("*/*.json"):
        if p.name.startswith(("OPEN", "PLAN")):
            try:
                ingest(read(p))
            except (ValueError, TypeError):
                pass
    rng = random.Random(13820261203)
    r = []
    for i in range(12):
        while True:
            h = rng.sample(range(49), 4)
            f = family(h)
            if f not in seen:
                break
        seen.add(f)
        r.append(dict(h=h, family=f, budget=32 if i % 2 == 0 else 64))
    write(
        D / "X1PLAN138.json",
        dict(
            rows=r,
            arms=arms,
            model_sha=P["model_sha"],
            scope="new prospective specialized fixed-root sample, old fixtures excluded; no training, Z fixed before data",
        ),
    )


def prospective():
    p = read(D / "X1PLAN138.json")
    ss = {a: side(a) for a in arms}
    cont = side("N")
    try:
        with (RUN / "x1_holdout138.jsonl").open("w") as f:
            for r in p["rows"]:
                h = r["h"].copy()
                b = r["budget"]
                for i in range(2):
                    if x.e.terminal(h) is not None:
                        break
                    order = arms.copy()
                    random.Random(138 + len(h) + sum(h)).shuffle(order)
                    rr = {a: x.fresh(ss[a], h, b) for a in order}
                    roll = {
                        m: x.continuation(cont, h, m)
                        for m in sorted({z["best"] for z, c in rr.values()})
                    }
                    out = {
                        a: x.outcome(z, c, roll[z["best"]]["wdl"], b)
                        for a, (z, c) in rr.items()
                    }
                    f.write(
                        json.dumps(
                            dict(
                                family=r["family"],
                                h=h,
                                budget=b,
                                results=rr,
                                continuations=roll,
                                outcomes=out,
                            ),
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    f.flush()
                    h = roll[rr["N"][0]["best"]]["history"][: len(h) + 2]
                print("X1_HOLDOUT", r["family"], flush=True)
    finally:
        for s in [*ss.values(), cont]:
            s.close()


if __name__ == "__main__":
    plan()
    fixture()
    prospective()
