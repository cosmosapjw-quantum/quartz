"""Exact continuation for the frozen set of positions with at most 8 empty cells."""

from contextlib import closing
import gzip
import json
from pathlib import Path
import subprocess
from . import a3_data as a, dev_replay as d
from .dev_replay import require, digest, fingerprint
from .joint_heads import project

SIZE = dict(othello6=36, othello8=64, hex5=25, gravity_connect4=42, gomoku7=49)


def vacant(k, m):
    n = SIZE[k]
    return n - 4 - sum(x != n for x in m) if k.startswith("othello") else n - len(m)


def tighten(games, proc):
    nodes = count = 0
    for g in games:
        k = g["lane"]
        for r in g["rows"]:
            if vacant(k, r["moves"]) > 8:
                continue
            print(k, *r["moves"], file=proc.stdin, flush=True)
            cost, b = json.loads(proc.stdout.readline())
            require(
                all(
                    i == j and l0 <= lo == hi <= h0
                    for (i, l0, h0), (j, lo, hi) in zip(r["bounds"], b, strict=True)
                ),
                "interval",
            )
            _, report = a.targets(r["visits"], b)
            r.update(
                bounds=b,
                exact_nodes=cost,
                value=project(r["z"], b),
                survivors=sum(v == max(y[1] for y in b) for _, v, _ in b),
                **report,
            )
            nodes += cost
            count += 1
    return count, nodes


def main():
    from . import dev_learning as learn

    dst = a.ROOT / "data"
    orig = dst / "run"
    meta = json.loads((a.DOC / "SHALLOW.json").read_text())
    require(
        digest(orig / "raw.gz") == meta["raw"]
        and digest(Path(a.__file__)) == meta["source"]
        and digest(orig / "opens.json") == meta["opens"],
        "base",
    )
    with gzip.open(orig / "raw.gz", "rt") as f:
        games = list(map(json.loads, f))
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        blocked = a.historic(enc, learn)
        plan = json.loads((orig / "opens.json").read_text())
        for k in d.GAMES:
            blocked[k].update(o["opening_hash"] for o in plan["clock"][k])
            require(
                [len(blocked[k]), fingerprint(sorted(blocked[k]))]
                == plan["blocked"][k],
                "exclusion",
            )
    require(a.select(games, blocked)[0] == meta["counts"], "raw replay")
    src = dst / "solver.rs"
    src.write_bytes(
        Path("prototype/gq4/src/lib.rs").read_bytes()
        + b"\n"
        + Path("prototype/engine3/endings.rs").read_bytes()
    )
    subprocess.run(
        ["rustc", "--edition=2021", "-O", src, "-o", dst / "solver"], check=True
    )
    with subprocess.Popen(
        [dst / "solver"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as p:
        n, nodes = tighten(games, p)
        p.stdin.close()
    require(p.returncode == 0, "solver")
    counts, rows = a.select(games, blocked)
    (dst / "rows.json").write_text(d.encode(rows))
    stats = {}
    for role in ("train", "eval"):
        sub = [r for r in rows if r["role"] == role]
        strict = [r for r in sub if r["strict"]]
        stats[role] = dict(
            positive=len(sub),
            strict=len(strict),
            games=len({(r["lane"], r["gid"]) for r in strict}),
            mean_lower=sum(float(a.F(r["gain"])) for r in sub) / len(sub),
            unique_best=sum(r["survivors"] == 1 for r in strict),
            dominated_to_best=sum(
                dict((i, u) for i, lo, u in r["bounds"])[r["original"]]
                < max(lo for _, lo, _ in r["bounds"])
                for r in strict
            ),
        )
    print(stats, flush=True)
    require(all(s["strict"] > 0 for s in stats.values()), "no reversal")
    out = dict(
        **d.DEV,
        raw=meta["raw"],
        opens=meta["opens"],
        refinement=digest(a.DOC / "REFINE.md"),
        source=digest(Path(__file__)),
        solver=digest(src),
        engine=digest(dst / "solver"),
        exact=n,
        extra_nodes=nodes,
        panel=fingerprint(rows),
        counts=counts,
        stats=stats,
    )
    (dst / "DATA.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
