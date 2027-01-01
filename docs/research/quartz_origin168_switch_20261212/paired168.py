"""C09 follow-up. Independent fresh collection; two sources and a mixed evaluation set."""

import gzip, json, subprocess, concurrent.futures, random
import model168 as m
from generate168 import RUN, BIN, D, OLD, FAMILY, digest


def collect(task):
    lane, kind = task
    obs = OLD / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    seed = (
        168900
        + 100 * list(FAMILY).index(lane)
        + dict(fixed=0, signed=0, tfix=3, tsign=4)[kind]
    )
    fixed = kind in ("fixed", "tfix")
    cmd = [
        "selfplay_data",
        lane,
        8,
        seed,
        "fixed" if fixed else "signed_switch",
        "stat" if fixed else "plastic_ctm",
        "none" if fixed else obs,
        "none",
        2000,
    ]
    raw = subprocess.check_output([BIN, "--coevol166", *map(str, cmd)], timeout=120)
    file = RUN / f"paired_{lane}_{kind}.jsonl.gz"
    file.write_bytes(gzip.compress(raw, mtime=0))
    return (file.name, digest(file))


def dataset():
    db, counts = {}, {}
    for lane in FAMILY:

        def load(k):
            with gzip.open(RUN / f"paired_{lane}_{k}.jsonl.gz") as f:
                g = [json.loads(l) for l in f]
            assert len({x["game_id"] for x in g}) == 8
            return g

        def key(x):
            return (x["player"], tuple(x["planes"]), tuple(sorted(x["legal"])))

        a, b, ta, tb = map(load, ("fixed", "signed", "tfix", "tsign"))
        seen = set(map(key, a + b))
        ta, tb = [[x for x in group if key(x) not in seen] for group in (ta, tb)]

        def match(x, y):
            n = min(len(x), len(y))
            assert n > 0
            k = min(sum(r["finished"] for r in x), sum(r["finished"] for r in y))

            def select(rows):
                random.Random(168).shuffle(rows)
                ok = [r for r in rows if r["finished"]][:k]
                incl = {id(r) for r in ok}
                return (
                    ok
                    + [dict(r, finished=False) for r in rows if id(r) not in incl][
                        : n - k
                    ]
                )

            return select(x), select(y), n, k

        a, b, n, k = match(a, b)
        ta, tb, nt, kt = match(ta, tb)
        db[lane] = dict(fixed=m.batch(a), signed=m.batch(b), test=m.batch(ta + tb))
        counts[lane] = dict(policy=n, value=k, heldout=2 * nt, labelled=2 * kt)
    return db, counts


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        hashes = dict(
            pool.map(
                collect,
                [(l, s) for s in ("fixed", "signed", "tfix", "tsign") for l in FAMILY],
            )
        )
    (D / "paired_panel.json").write_text(json.dumps(hashes, indent=2) + "\n")
    m.main(dataset, [(True, "fixed"), (True, "signed")], "paired_")
