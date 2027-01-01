from checkpoint123 import *
import panel123 as p
from math123 import rate
from fractions import Fraction as F
import collections as C, math


def selected(r, a, m):
    return p.selected_fixed(r, a, m)


def distortion(rows, keys):
    groups = C.defaultdict(list)
    for r, k in zip(rows, keys):
        groups[k].append(r)
    n = len(rows)
    opt = sum(max(p.utility(r, a) for a in p.FIXED) for r in rows) / n
    best = (
        sum(
            max(sum(p.utility(r, a) for r in rs) for a in p.FIXED)
            for rs in groups.values()
        )
        / n
    )
    return dict(
        groups=len(groups),
        entropy_nats=-sum(
            len(rs) / n * math.log(len(rs) / n) for rs in groups.values()
        ),
        best_value=float(best),
        D=float(opt - best),
    )


def run():
    m = read(D / "MODEL123.json")
    tr = p.load("causaldev")
    te = p.load("causaltest")
    out = {}
    for s, rows in (("causaldev", tr), ("causaltest", te)):
        keys = [p.first_bin(r["arms"]["S"]) for r in rows]
        n = len(rows)
        oracle = sum(max(p.utility(r, a) for a in p.FIXED) for r in rows) / n
        u = {a: sum(p.utility(r, a) for r in rows) / n for a in p.FIXED}
        d = [
            [
                float(max(p.utility(r, b) for b in p.FIXED) - p.utility(r, a))
                for a in p.FIXED
            ]
            for r in rows
        ]
        coarse = distortion(rows, [0] * n)
        gap = distortion(rows, [k & 1 for k in keys])
        known = distortion(rows, [k >> 1 for k in keys])
        joint = distortion(rows, keys)
        assert (
            joint["D"] <= min(gap["D"], known["D"]) + 1e-12
            and max(gap["D"], known["D"]) <= coarse["D"] + 1e-12
        )
        vals = {
            a: float(sum(p.utility(r, selected(r, a, m)) for r in rows) / n)
            for a in "PQBH"
        }
        c = C.Counter()
        choices = C.Counter()
        for r in rows:
            for a in "PQBH":
                f = selected(r, a, m)
                choices[a + "__" + f] += 1
                if a in r["arms"]:
                    assert p.utility(r, a) == p.utility(r, f)
            for a, b in (("F", "R"), ("D", "R"), ("U", "V"), ("J", "V")):
                c[a + "_better"] += p.utility(r, a) > p.utility(r, b)
                c[a + "_changed"] += r["arms"][a]["best"] != r["arms"][b]["best"]
        out[s] = dict(
            n=n,
            oracle=float(oracle),
            fixed={a: float(v) for a, v in u.items()},
            learned=vals,
            policy_alias_BH=m["first"][0] == m["first"][1],
            choices=dict(choices),
            sequence=dict(c),
            partitions=dict(constant=coarse, gap=gap, known=known, joint=joint),
            rate=[rate(d, beta) for beta in (1, 4, 16, 64)],
            scope="finite empirical label channel, actual utility distortion, in-sample partition upper envelopes; no operational iid coding claim or runtime oracle",
        )
    # Complete treatment paths allow exact conditional logging expectation/variance.
    # First logger uniform among T,S,R,V; second uniform among three recipes
    # on R/V. Absorbing T/S are one-stage paths. All no-op versions retained.
    paths = [("T", "T", F(1, 4)), ("S", "S", F(1, 4))] + [
        (f, a, F(1, 12)) for f, ls in (("R", "RFD"), ("V", "VUJ")) for a in ls
    ]
    assert sum(w for _, _, w in paths) == 1

    def target(r, a):
        fixed = selected(r, a, m)
        return ("R" if fixed in "RFD" else "V" if fixed in "VUJ" else fixed, fixed)

    def nuisance0(r, a):
        k = p.first_bin(r["arms"]["S"])
        rs = [x for x in tr if p.first_bin(x["arms"]["S"]) == k] or tr
        return sum(p.utility(x, target(x, a)[1]) for x in rs) / len(rs)

    def nuisance1(r, f, a):
        k = p.postbin(r["arms"][f])
        rs = [x for x in tr if p.postbin(x["arms"][f]) == k] or tr
        return sum(p.utility(x, a) for x in rs) / len(rs)

    def scores(r, a, wf, wa):
        f, t = target(r, a)
        v = nuisance0(r, a)
        y = p.utility(r, wa)
        if f in "TS":
            return (4 * y if wf == f else F(0), v + (4 * (y - v) if wf == f else 0))
        m1 = nuisance1(r, f, t)
        return (
            12 * y if (wf, wa) == (f, t) else F(0),
            v
            + (4 * (m1 - v) if wf == f else 0)
            + (12 * (y - m1) if (wf, wa) == (f, t) else 0),
        )

    n = len(te)
    dr = {}
    for a in "PQBH":
        total = vi = vd = F(0)
        same = 0
        for r in te:
            y = p.utility(r, target(r, a)[1]) - p.utility(r, "T")
            total += y
            same += target(r, a) == ("T", "T")
            vals = []
            for f, w, q in paths:
                i, d = scores(r, a, f, w)
                it, dt = scores(r, "T", f, w)
                vals.append((q, i - it, d - dt))
            assert sum(q * i for q, i, d in vals) == y == sum(q * d for q, i, d in vals)
            vi += sum(q * (i - y) ** 2 for q, i, d in vals)
            vd += sum(q * (d - y) ** 2 for q, i, d in vals)
        dr[a] = dict(
            target=float(total / n),
            same_as_T=same,
            IPW_variance=float(vi / n**2),
            DR_variance=float(vd / n**2),
            ratio=float(vd / vi) if vi else None,
            exact_checks=n,
        )
    out["sequential_DR"] = dict(
        contrasts=dr,
        scope="hypothetical known two-step random logger enumerated on all actual paths, frozen training nuisance, finite conditional variance; not actual randomized logging or asymptotic guarantee",
    )
    write(D / "DIAGNOSTICS123.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
