from checkpoint122 import *
import panel122 as p, experiment122 as ex
from fractions import Fraction as F
import collections as C, math, random


def mi(xs, ys):
    c = C.Counter(zip(xs, ys))
    a = C.Counter(xs)
    b = C.Counter(ys)
    n = len(xs)
    return sum(v / n * math.log(v * n / (a[x] * b[y])) for (x, y), v in c.items())


def run():
    model = read(D / "MODEL122.json")
    train = p.load("causaldev")
    test = p.load("causaltest")
    out = {}
    for split, rows in (("causaldev", train), ("causaltest", test)):
        bins = [p.state_bin(r["arms"]["S"]) for r in rows]
        ys = [
            max(range(len(p.FIXED)), key=lambda a: p.utility(r, p.FIXED[a]))
            for r in rows
        ]
        oracle = sum(max(p.utility(r, a) for a in p.FIXED) for r in rows) / len(rows)
        u = {a: sum(p.utility(r, a) for r in rows) / len(rows) for a in p.FIXED}
        e = sum(
            p.utility(r, p.FIXED[model["choice"][k]]) for r, k in zip(rows, bins)
        ) / len(rows)
        g = sum(
            sum(
                model["dist"][k][i] * float(p.utility(r, a))
                for i, a in enumerate(p.FIXED)
            )
            for r, k in zip(rows, bins)
        ) / len(rows)
        best_rules = [
            sum(p.utility(r, p.FIXED[rule[k]]) for r, k in zip(rows, bins)) / len(rows)
            for rule in model["rules"]
        ]
        c = C.Counter()
        delta = []
        for r in rows:
            ds = {a: p.utility(r, a) for a in ("S", "R", "V", "F", "D")}
            delta.append(ds["D"] - ds["R"] - ds["V"] + ds["S"])
            fs = (ex.decision(r["arms"]["F"]) or {}).get("proofs", [])
            dp = (ex.decision(r["arms"]["D"]) or {}).get("proofs", [])
            c["R_admitted"] += bool(
                (ex.decision(r["arms"]["R"]) or {}).get("proofs", [])
            )
            c["F_resumed"] += bool(fs and len(fs[0]["slices119"]) == 2)
            c["D_second"] += len(dp) == 2
            c["F_improved_over_R"] += ds["F"] > ds["R"]
            c["D_improved_over_R"] += ds["D"] > ds["R"]
            c["joint_D_beats_both_single"] += ds["D"] > max(ds["R"], ds["V"])
            c["R_V_same_as_STOP"] += (
                r["arms"]["R"]["best"]
                == r["arms"]["V"]["best"]
                == r["arms"]["S"]["best"]
            )
            c["D_changes_when_both_single_same"] += (
                r["arms"]["R"]["best"]
                == r["arms"]["V"]["best"]
                == r["arms"]["S"]["best"]
                and r["arms"]["D"]["best"] != r["arms"]["S"]["best"]
            )
        out[split] = dict(
            n=len(rows),
            best_fixed=max(u, key=u.get),
            best_fixed_value=float(max(u.values())),
            oracle=float(oracle),
            oracle_headroom=float(oracle - max(u.values())),
            distortion={a: float(oracle - v) for a, v in u.items()},
            fitted_E=float(e),
            gibbs_expected=g,
            best_class_in_sample=float(max(best_rules)),
            best_class_headroom=float(max(best_rules) - max(u.values())),
            I_nats=dict(
                depth=mi([k >> 1 for k in bins], ys),
                gap=mi([k & 1 for k in bins], ys),
                joint=mi(bins, ys),
            ),
            oracle_action_counts={p.FIXED[k]: v for k, v in C.Counter(ys).items()},
            bin_counts=dict(C.Counter(bins)),
            sequence_counts=dict(c),
            interaction_D_R_V_S=float(sum(delta) / len(delta)),
            scope="empirical plugin MI over finite root and tie-chosen macro oracle; no bias correction, no population or IIT Phi inference; fixed recipe interaction includes readout, feasibility and costs",
        )
        if split == "causaltest":
            assert all(
                p.utility(r, "E") == p.utility(r, p.FIXED[model["choice"][k]])
                for r, k in zip(rows, bins)
            )
            out[split]["actual_G"] = float(
                sum(p.utility(r, "G") for r in rows) / len(rows)
            )
            out[split]["actual_E"] = float(
                sum(p.utility(r, "E") for r in rows) / len(rows)
            )
            out[split]["actual_E_choices"] = dict(
                C.Counter(
                    p.chosen(
                        r["arms"]["E"],
                        "E",
                        [
                            1
                            if i in r["opening"]["moves"][::2]
                            else -1
                            if i in r["opening"]["moves"][1::2]
                            else 0
                            for i in range(49)
                        ],
                        1,
                    )
                    for r in rows
                )
            )
            out[split]["actual_G_choices"] = dict(
                C.Counter(
                    p.chosen(
                        r["arms"]["G"],
                        "G",
                        [
                            1
                            if i in r["opening"]["moves"][::2]
                            else -1
                            if i in r["opening"]["moves"][1::2]
                            else 0
                            for i in range(49)
                        ],
                        1,
                    )
                    for r in rows
                )
            )
    # Wager known-propensity policy contrast, using independently fitted nuisance
    # means from complete training roots. Exact conditional variance over each
    # possible randomized logging action, not actually missing treatment labels.
    trainbins = {
        k: [r for r in train if p.state_bin(r["arms"]["S"]) == k] for k in range(4)
    }

    def mean(k, a):
        z = trainbins[k] or train
        return sum(p.utility(r, a) for r in z) / len(z)

    n = len(test)
    K = len(p.FIXED)
    contrasts = {}
    for policy in ("E", "G"):
        for baseline in ("S", "T", "X"):
            ipwvar = drvar = F(0)
            target = F(0)
            same = 0
            for r in test:
                k = p.state_bin(r["arms"]["S"])
                b = [
                    1
                    if i in r["opening"]["moves"][::2]
                    else -1
                    if i in r["opening"]["moves"][1::2]
                    else 0
                    for i in range(49)
                ]
                a = p.chosen(r["arms"][policy], policy, b, 1)
                d = p.utility(r, a) - p.utility(r, baseline)
                target += d
                same += a == baseline
                v = {}
                m1 = mean(k, a)
                m0 = mean(k, baseline)
                for w in p.FIXED:
                    y = p.utility(r, w)
                    ipw = K * (int(w == a) - int(w == baseline)) * y
                    dr = (
                        m1
                        - m0
                        + K * (int(w == a) * (y - m1) - int(w == baseline) * (y - m0))
                    )
                    v[w] = (ipw, dr)
                assert (
                    sum(z[0] for z in v.values()) / K
                    == d
                    == sum(z[1] for z in v.values()) / K
                )
                ipwvar += sum((z[0] - d) ** 2 for z in v.values()) / K
                drvar += sum((z[1] - d) ** 2 for z in v.values()) / K
            contrasts[policy + "__" + baseline] = dict(
                target=float(target / n),
                same_policy=same,
                known_e=1 / K,
                conditional_IPW_variance=float(ipwvar / n**2),
                conditional_AIPW_variance=float(drvar / n**2),
                variance_ratio=float(drvar / ipwvar) if ipwvar else None,
                exact_expectation_checks=n,
            )
    out["masking"] = dict(
        contrasts=contrasts,
        scope="all actual potential outcomes retained, hypothetical independent uniform logger per fixed root; exact conditional expectations and variances with held-out nuisance, NOT a population confidence interval or missing-data experiment",
    )
    write(D / "DIAGNOSTICS122.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run()), flush=True)
