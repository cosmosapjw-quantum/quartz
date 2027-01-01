"""Compare the same native controller with the external and in-process proof paths."""

from contextlib import closing
from pathlib import Path
from statistics import median
from time import monotonic_ns
import gzip
import json
import math
import os

from prototype.gq4.adapter import Gate
from . import dev_replay as d
from .dev_replay import require, digest
from .proto_replay import corpus, LANES


def summarize(ns):
    require(ns and all(type(x) is int and x > 0 for x in ns), "nonpositive time")
    return dict(
        n=len(ns),
        sum=sum(ns),
        median=median(ns),
        p99=sorted(ns)[math.ceil(0.99 * len(ns)) - 1],
        late8=sum(x > 8000000 for x in ns),
    )


def replay_request(h, r):
    z = dict(cmd="gq4_replay", game="gomoku7", moves=h, gq4="veto")
    if not r["skipped"]:
        z.update(chosen_idx=r["proposed"], visit_probs=r["visits"])
    return z


def verify(r, z):
    g = z["gq4"]
    a = g["proof"]["bounds"]
    b = [(i, t) for i, n, t in g["probes"]]
    require(
        z["chosen_idx"] == r["best"]
        and g["first"] == r.get("proposed", r["best"])
        and g["skipped"] is r["skipped"]
        and a == r["cert"]["bounds"]
        and g["probes_count"] == len(b)
        and b == [(p["a"], p["table"]) for p in r.get("probes", [])],
        "interval or selection divergence",
    )
    return len(a), sum(len(t) for _, t in b)


def response(s, req):
    r = s.send(req)["response"]
    require("error" not in r, str(r.get("error")))
    return r


def arm_order(phase, i, length):
    require(phase in (0, 1) and 0 <= i < length, "order")
    j = i if phase == 0 else length - 1 - i
    return (0, 1) if (j + phase) % 2 == 0 else (1, 0)


def paired(src, run, raw, tag, s=None):
    out = []
    for phase, seq in enumerate((src, src[::-1])):
        t = [[], []]
        for i, x in enumerate(seq):
            states = []
            for k in arm_order(phase, i, len(src)):
                if s:
                    require(
                        response(s, dict(cmd="configure_prod", clear_cache=True))[
                            "configured"
                        ],
                        "reset",
                    )
                ns, state = run(x, k)
                t[k].append(ns)
                states.append(state)
            require(states[0] == states[1], f"{tag} changed at {i}: {states}")
            print(json.dumps([tag, phase, i, t[0][-1], t[1][-1], states[0]]), file=raw)
        old, new = map(summarize, t)
        out.append(dict(ipc=old, native=new, ratio=old["sum"] / new["sum"]))
    return out


def saved(s, gate, raw):
    src = []
    nr = nb = changes = skips = 0
    for tag in ("veto", "replica", "k04"):
        for h, r in corpus(tag):
            q = replay_request(h, r)
            a, b = verify(r, response(s, dict(q, gq4_trace=True)))
            nr += a
            nb += b
            changes += int(r.get("proposed", r["best"]) != r["best"])
            skips += int(r["skipped"])
            src.append((q, h, r))
    require((len(src), nr, nb) == (1188, 47535, 127932), "coverage")

    def execute(t, native):
        q, h, r = t

        def callback():
            return r["proposed"], r["visits"]

        start = monotonic_ns()
        if native:
            v = response(s, q)
            a = v["chosen_idx"]
            skip = v["gq4"]["skipped"]
        else:
            v = gate.choose("gomoku7", h, callback)
            a, skip = v.action, v.skipped
        elapsed = monotonic_ns() - start
        require(a == r["best"] and skip is r["skipped"], "wrong timed decision")
        return elapsed, [a, skip]

    for k in (0, 1):
        for t in src[:10]:
            execute(t, k)
    return dict(
        n=len(src),
        roots=nr,
        post=nb,
        changes=changes,
        skips=skips,
        passes=paired(src, execute, raw, "replay"),
    )


def mcts(s, gate, raw):
    lanes = {}
    for il, g in enumerate(LANES):
        ops = response(
            s, dict(cmd="sample_openings", lane=g, n_pairs=64, seed=6601000 + il)
        )["openings"]
        require(len(ops) == 64, "panel")
        src = []
        for i, op in enumerate(ops):
            q = d.request(g, op["moves"], d.A, 6602000 + 100 * il + i, False, "virtual")
            q["virtual_clock_blocks"] = 4
            src.append((q, dict(q, gq4="veto")))

        def run(pair, native):
            base, child = pair
            z = {}

            def callback():
                nonlocal z
                z = response(s, base)
                return z["chosen_idx"], z["visit_probs"]

            start = monotonic_ns()
            if native:
                z = response(s, child)
                a = z["chosen_idx"]
                first = z["gq4"]["first"]
                skip = z["gq4"]["skipped"]
            else:
                c = gate.choose(g, base["moves"], callback)
                a, first, skip = c.action, c.first, c.skipped
            dt = monotonic_ns() - start
            require(
                z.get("sims_total", 0) <= 64 and (not skip or not z.get("sims_total")),
                "budget",
            )
            return dt, [
                a,
                first,
                skip,
                z.get("sims_total", 0),
                d.fingerprint(z.get("visit_probs", [])),
                z.get("root_value"),
            ]

        for i in range(4):
            response(s, dict(cmd="configure_prod", clear_cache=True))
            run(src[i], i % 2)
        lanes[g] = dict(openings=d.fingerprint(ops), passes=paired(src, run, raw, g, s))
    return lanes


def main():
    path = Path(os.environ["V2"]) / "bench"
    exe = Path(os.environ["D_BUILD"]) / "native/release/mcts_demo"
    old = d.OUT / "proto01/speed/proto_gate"
    require(
        digest(old)
        == "66df71a4e94faf23cda9b9a78151a27586fa3b96a668277cbbd8ade8c20e0c83",
        "old identity",
    )
    log = path / "paired.jsonl.gz"
    with (
        closing(
            d.PersistentServerV13(
                exe, env={"Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1"}
            )
        ) as s,
        Gate(old) as gate,
        gzip.open(log, "wt") as raw,
    ):
        a = saved(s, gate, raw)
        print(a, flush=True)
        b = mcts(s, gate, raw)
    out = dict(
        **d.DEV,
        engine=digest(exe),
        reference=digest(old),
        source=digest(Path(__file__)),
        raw=digest(log),
        replay=a,
        search=b,
    )
    for field, group in [("saved", [a]), ("MCTS", list(b.values()))]:
        print(
            field,
            [
                sum(x["passes"][i][k]["sum"] for i in range(2) for x in group) * 1e-6
                for k in ["ipc", "native"]
            ],
        )
    (path / "BENCH.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
