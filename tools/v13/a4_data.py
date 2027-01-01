"""Fixed bounded legal-prefix sample, exact certificates and one-block proposals."""

from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
import gzip
import json
from pathlib import Path
import random
import subprocess
from . import a3_data as prev, a3_confirm as q, dev_replay as d
from .dev_replay import digest, require, fingerprint

ROOT = d.OUT / "alpha04"
DOC = prev.DOC.with_name("quartz-alpha4-20270101")
LANES = prev.LANES
SOLVER = prev.ROOT / "data/solver"
SEED = 24010000


def history(k, rng):
    start = q.start(k)
    for _ in range(10000):
        b, w, m = start, 1, []
        while b.count(0) > 8:
            items = [(i, c) for i, c in q.options(k, b, w).items() if c is not None]
            if not items:
                break
            i, b = rng.choice(items)
            m.append(i)
            w = 3 - w
        if b.count(0) == 8:
            opts = q.options(k, b, w)
            if opts:
                return m, opts, w
    raise ValueError("no eligible prefix")


def group(k, gid):
    rng = random.Random(SEED + LANES.index(k) * 100000 + gid)
    for j in range(8):
        m, opts, w = history(k, rng)
        if j == 0:
            first = (m, opts, w)
        if None not in opts.values():
            break
    else:
        m, opts, w = first
    return [m] + [
        m + [i] for i, b in opts.items() if b is not None and q.options(k, b, 3 - w)
    ]


def freeze(enc, learn):
    blocked = prev.historic(enc, learn)
    old = prev.ap.read(prev.DOC / "opens.json")
    for lane in d.GAMES:
        blocked[lane].update(
            o["opening_hash"] for o in old["clock"][lane] + old["games"].get(lane, [])
        )
    raw = prev.ROOT / "data/run/raw.gz"
    require(digest(raw) == prev.ap.read(prev.DOC / "DATA.json")["raw"], "history")
    with gzip.open(raw, "rt") as f:
        for g in map(json.loads, f):
            blocked[g["lane"]].update(r["orbit"] for r in g["rows"])
    for k in LANES:
        with gzip.open(prev.ROOT / "clock/raw" / (k + ".gz"), "rt") as f:
            seen = {
                tuple(g["moves"][: r["ply"]])
                for g in map(json.loads, f)
                for r in g["turns"]
            }
        with gzip.open(prev.ROOT / "live/games.gz", "rt") as f:
            seen.update(
                tuple(g["moves"][:i])
                for g in map(json.loads, f)
                if g["summary"]["lane"] == k
                for i in range(len(g["moves"]) - len(g["trace"]), len(g["moves"]))
            )
        for h in sorted(seen):
            blocked[k].add(learn.symmetry_orbit_key_v174(k, enc.read(k, list(h)))[2])
    clock = {k: [] for k in d.GAMES}
    for j in range(10):
        bank = learn.opening_pools(
            enc, d.BIN, learn.ALL_LANES, "L04_dev_alpha04_clock_" + str(j)
        )
        for k in d.GAMES:
            for op in bank["eval"][k] + bank["train"][k]:
                if len(clock[k]) < 3 and op["opening_hash"] not in blocked[k]:
                    clock[k].append(op)
                    blocked[k].add(op["opening_hash"])
        if all(len(v) == 3 for v in clock.values()):
            break
    require(all(len(v) == 3 for v in clock.values()), "clock openings")
    dst = ROOT / "data"
    (dst / "blocked.json").write_text(
        d.encode({k: sorted(v) for k, v in blocked.items()})
    )
    schedules = {}
    for k in LANES:
        schedules[k] = [group(k, i) for i in range(96)]
        print("prefixes", k, sum(map(len, schedules[k])), flush=True)
    plan = dict(
        clock=clock,
        groups=schedules,
        exclusion=digest(dst / "blocked.json"),
        protocol=digest(DOC / "PROTOCOL.md"),
    )
    (dst / "opens.json").write_text(d.encode(plan))
    return blocked, plan


def run_one(enc, learn, srv, proc, k, gid, j, m):
    r = enc.read(k, m)
    require(not r["finished"] and r["legal"], "unfinished")
    seed = SEED + LANES.index(k) * 100000 + gid * 100 + j
    require(
        srv.send(dict(cmd="configure_prod", clear_cache=True))["response"][
            "configured"
        ],
        "cache",
    )
    rep = srv.send(prev.one(k, m, d.A, seed, False, "virtual"), timeout_ms=5000)[
        "response"
    ]
    pi = rep["visit_probs"]
    require(
        rep["chosen_idx"] in r["legal"]
        and rep["gpu_blocks"] == 0
        and rep["blocks"] <= 1
        and not rep["evaluator_loaded"]
        and all(i in r["legal"] for i, _ in pi),
        "proposal",
    )
    print(k, *m, file=proc.stdin, flush=True)
    cost, b = json.loads(proc.stdout.readline())
    require(
        r["legal"] == [i for i, lo, u in b] and all(lo == u for _, lo, u in b), "proof"
    )
    _, cert = prev.targets(pi, b)
    value = max(lo for _, lo, _ in b)
    return dict(
        lane=k,
        gid=gid,
        role="train" if gid < 72 else "eval",
        index=j,
        seed=seed,
        orbit=learn.symmetry_orbit_key_v174(k, r)[2],
        moves=m,
        player=r["player"],
        chosen=rep["chosen_idx"],
        visits=pi,
        bounds=b,
        z=value,
        value=value,
        exact_nodes=cost,
        sims=rep["sims_total"],
        survivors=sum(lo == value for _, lo, _ in b),
        **cert,
    )


def select(raw, blocked):
    owners = defaultdict(set)
    for r in raw:
        owners[r["lane"], r["orbit"]].add(r["gid"])
    seen = set()
    out = []
    counts = defaultdict(Counter)
    for r in raw:
        k = r["lane"]
        key = k, r["orbit"]
        c = counts[k + "/" + r["role"]]
        c.update(
            rows=1, sims=r["sims"], actions=len(r["bounds"]), nodes=r["exact_nodes"]
        )
        if key[1] in blocked[k] or key in seen or len(owners[key]) != 1:
            c["excluded"] += 1
            continue
        seen.add(key)
        if Fraction(r["gain"]) <= 0:
            continue
        c.update(positive=1, strict=int(r["strict"]), distinct=int(r["distinct"]))
        out.append(r)
    return dict(counts), out


def main():
    from . import dev_learning as learn

    dst = ROOT / "data"
    require(
        digest(SOLVER) == prev.ap.read(prev.DOC / "DATA.json")["engine"]
        and digest(d.BIN) == d.BINARY,
        "tools",
    )
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        blocked, plan = freeze(enc, learn)
        print("frozen", fingerprint(plan), flush=True)
        raw = []
        with (
            closing(
                d.PersistentServerV13(
                    d.BIN,
                    env={
                        "QUARTZ173_PROD": "1",
                        "Q170_CACHE_FAST": "1",
                        "RAYON_NUM_THREADS": "1",
                    },
                )
            ) as srv,
            subprocess.Popen(
                [SOLVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            ) as proc,
            gzip.open(dst / "raw.gz", "xt", compresslevel=1) as fp,
        ):
            for k, groups in plan["groups"].items():
                for gid, hs in enumerate(groups):
                    for j, m in enumerate(hs):
                        r = run_one(enc, learn, srv, proc, k, gid, j, m)
                        fp.write(d.encode(r) + "\n")
                        raw.append(r)
                print("solved", k, len(raw), flush=True)
            proc.stdin.close()
        require(proc.returncode == 0, "solver")
    counts, rows = select(raw, blocked)
    stats = {}
    for role in ("train", "eval"):
        sub = [r for r in rows if r["role"] == role]
        strict = [r for r in sub if r["strict"]]
        stats[role] = dict(
            positive=len(sub),
            strict=len(strict),
            distinct=sum(r["distinct"] for r in sub),
            non_othello=sum(not r["lane"].startswith("othello") for r in strict),
            mean_lower=sum(float(Fraction(r["gain"])) for r in sub) / len(sub),
        )
    (dst / "rows.json").write_text(d.encode(rows))
    out = dict(
        **d.DEV,
        engine=digest(SOLVER),
        source=digest(Path(__file__)),
        opens=fingerprint(plan),
        panel=fingerprint(rows),
        raw=digest(dst / "raw.gz"),
        binary=d.BINARY,
        stats=stats,
        counts=counts,
    )
    (dst / "DATA.json").write_text(json.dumps(out, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()
