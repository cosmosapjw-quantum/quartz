"""Reconstruct the full frozen proof panel and identify policy-neutral examples."""

import gzip
import json
from collections import Counter
from contextlib import closing
from fractions import Fraction
from . import a4_data as a, a4_confirm as check, dev_replay as d
from .dev_replay import require, digest, fingerprint

ROOT = a.ROOT.with_name("alpha05")
DOC = a.DOC.with_name("quartz-alpha5-20270101")
BASE = a.ROOT / "data"


def width(r):
    q = {i: x for i, x, y in r["bounds"] if x == y and x in (-1, 0, 1)}
    require(
        q
        and len(q) == len(r["bounds"])
        and max(q.values()) == r["value"]
        and r["player"] == (-1) ** len(r["moves"]),
        "invalid WDL",
    )
    return max(q.values()) - min(q.values())


def panel():
    meta = json.loads((a.DOC / "DATA.json").read_text())
    require(
        digest(BASE / "raw.gz") == meta["raw"]
        and digest(BASE / "blocked.json")
        == json.loads((BASE / "opens.json").read_text())["exclusion"],
        "raw",
    )
    old = json.loads((BASE / "blocked.json").read_text())
    history = {k: set(ids) for k, ids in old.items()}
    result = []
    with gzip.open(BASE / "raw.gz", "rt") as stream:
        for r in map(json.loads, stream):
            k = r["lane"]
            if r["orbit"] in history[k]:
                continue
            history[k].add(r["orbit"])
            require(
                r["role"] == ("train" if r["gid"] < 72 else "eval")
                and 0 <= r["gid"] < 96,
                "partition",
            )
            if width(r) == 0:
                require(Fraction(r["gain"]) == 0, "flat gain")
            result.append(r)
    require(
        fingerprint([r for r in result if Fraction(r["gain"]) > 0]) == meta["panel"],
        "alpha4",
    )
    return result


def openings():
    from . import dev_learning as learn

    frozen = json.loads((BASE / "opens.json").read_text())
    blocked = json.loads((BASE / "blocked.json").read_text())
    taken = {
        k: set(blocked[k]) | {o["opening_hash"] for o in frozen["clock"][k]}
        for k in d.GAMES
    }
    result = {k: [] for k in d.GAMES}
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        for j in range(24):
            pool = learn.opening_pools(
                enc, d.BIN, learn.ALL_LANES, "L04_dev_alpha05_clock_" + str(j)
            )
            for k in d.GAMES:
                for o in pool["eval"][k] + pool["train"][k]:
                    if (
                        len(result[k]) < (19 if k == "chess" else 3)
                        and o["opening_hash"] not in taken[k]
                    ):
                        result[k].append(o)
                        taken[k].add(o["opening_hash"])
            if all(len(v) == (19 if k == "chess" else 3) for k, v in result.items()):
                return result
    raise ValueError("missing opening")


def describe(rows):
    fields = Counter()
    for r in rows:
        k = r["lane"]
        pas = k.startswith("othello") and int(k[-1]) ** 2 in r["moves"]
        fields[
            (
                k,
                r["role"],
                width(r),
                len(r["moves"]),
                r["player"],
                int(pas),
                r["value"],
                len(r["bounds"]),
            )
        ] += 1
    return [list(key) + [n] for key, n in sorted(fields.items())]


def main():
    out = ROOT / "value"
    prev = json.loads((a.DOC / "rows.json").read_text())
    rec = check.replay(BASE / "raw.gz", BASE / "blocked.json", prev)
    require(rec["cross_role_boards"] == rec["cross_group_orbits"] == 0, "leak")
    rr = panel()
    ops = openings()
    (out / "OPEN.json").write_text(d.encode(ops))
    result = dict(
        **d.DEV,
        n=len(rr),
        proof=rec["raw"],
        actions=rec["actions"],
        retained=fingerprint(rr),
        openings=fingerprint(ops),
        summary=Counter(r["role"] + ("/vary" if width(r) else "/flat") for r in rr),
        fields="lane role spread ply player passed value legal_count n".split(),
        strata=describe(rr),
    )
    (out / "VALUE.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result["summary"], result["actions"], flush=True)


if __name__ == "__main__":
    main()
