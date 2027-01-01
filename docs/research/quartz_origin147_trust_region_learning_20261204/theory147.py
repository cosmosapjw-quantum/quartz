from checkpoint147 import *
from fractions import Fraction as F
from random import Random
from itertools import product

prev = ROOT / "docs/research/quartz_origin146_selective_learning_20261204"


def checks():
    rng = Random(147)
    n = 0
    strict = relaxed = partial = 0
    bad = 0
    soft = 0
    grid = [F(1), F(1, 2), F(1, 4), F(1, 8), F(0)]
    # Exact smooth quadratic losses on R^2, finite grid, stable base.
    for _ in range(6000):
        x = [F(rng.randrange(-8, 9), 4) for i in range(2)]
        target = [F(rng.randrange(-8, 9), 4) for i in range(2)]
        h = [F(rng.randrange(1, 9), 2) for i in range(2)]
        k = [F(rng.randrange(1, 9), 2) for i in range(2)]
        R = lambda z: sum(a * u * u / 2 for a, u in zip(h, z))
        A = lambda z: sum(a * (u - v) ** 2 / 2 for a, u, v in zip(k, z, target))
        g = [a * u for a, u in zip(h, x)]
        base = next(
            z
            for m in grid
            for z in [[u - F(2, 5) * m * v for u, v in zip(x, g)]]
            if R(z) <= R(x)
        )
        gain = R(x) - R(base)
        a = [w * (u - v) for w, u, v in zip(k, base, target)]

        def feasible(rho):
            for m in grid:
                z = [u - F(1, 5) * m * v for u, v in zip(base, a)]
                if R(z) <= R(base) + rho * gain and A(z) <= A(base):
                    return m, z

        m, z = feasible(F(0))
        u, v = feasible(F(1, 4))
        assert R(z) <= R(base) and R(v) <= R(x) - F(3, 4) * gain
        assert A(z) <= A(base) and A(v) <= A(base) and u >= m
        strict += m > 0
        relaxed += u > 0
        partial += 0 < u < 1
        bad += u > m
        n += 1
    for m in range(1, 5):
        for v in product((-1, 0, 1), repeat=m):
            p = [F(i + 1, m * (m + 1) // 2) for i in range(m)]
            top = max(v)
            T = [i for i in range(m) if v[i] == top]
            mass = sum(p[i] for i in T)
            q = [p[i] / mass if i in T else F(0) for i in range(m)]
            for alpha in (F(1, 4), F(1, 2), F(1)):
                z = [(1 - alpha) * a + alpha * b for a, b in zip(p, q)]
                assert sum(z) == 1 and sum(
                    (a - b) * u for a, b, u in zip(z, p, v)
                ) == alpha * (top - sum(a * u for a, u in zip(p, v)))
                assert sum(abs(a - b) for a, b in zip(z, p)) / 2 == alpha * (1 - mass)
                soft += 1
    write(
        D / "THEORY147.json",
        dict(
            quadratic_cases=n,
            strict_positive=strict,
            relaxed_positive=relaxed,
            relaxed_partial=partial,
            relaxed_larger=bad,
            soft_support_cases=soft,
            scope="exact finite quadratic base descent and finite auxiliary-grid feasibility. No global root generalization or monotone auxiliary benefit with larger alpha assumed. First feasible largest alpha, not maximal A gain.",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS147.json")
    m = w["seq146_proposal"]["masses"]
    w["seq147_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "M0": "M0",
                "OS": "OS",
                "OX": "OX",
                "LX": "LX",
                "TL": "LX",
                "J": "J",
                "E": "E",
                "X": "X",
                "P": "P",
                "S": "P",
                "U": "U",
                "G": "G",
                "D": "B",
                "T": "G",
                "R": "G",
                "BA": "B",
                "XA": "X",
                "A": "A",
                "AH": "AH",
                "AC": "A",
                "V": "V",
                "C3LI": "C3LI",
                "Selected": "Selected",
            }.items()
        },
        events=[],
        credited={},
        scope="typed capture token, actual trust-region line search, matched optimizer and calibrated allocation pilot",
    )
    write(D / "MATHHARNESS147.json", w)
    e = read(prev / "ENGINES146.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES147.json", e)
    anchors = {
        s: git("rev-parse", s)
        for s in (
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
            "af2f4c19:docs/research/quartz_p2_native_20261201/evidence/heldout/VERDICT.json",
        )
    }
    write(
        D / "DRIFT147.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT146.json",
                    "NEXT146.md",
                    "AUDIT146.json",
                    "MATHHARNESS146.json",
                    "DRIFT146.json",
                )
            },
            historical_p2=read(prev / "DRIFT146.json")["historical_p2"],
            findings=[
                "146 LX/OX end-to-end macro .665975 and export CPU .22189; actual same trace/records. G rejected1424/1920 and W1344/1920, all23 B. X/E local MSE .627366->.343000 but main270 exact states 261W9L0D. Balanced TTT E .5264 vs X .5332, coverage important. A/AH small switching change, proxy violations. Preserve original root controller, P1 decision loss per real cost, P3 emergent signatures, P4 measured costs; historical C3LI only scoped P2.",
                "147 TL validates raw policy at authentic evaluator boundary, no full rule replay of unselected receipts; exact proof still typed path and selected replay. T/R finite primary descent budget; D root-only same line search. Soft S and distinct matched Adam BA/XA. All23 native and real Rapfi, external compatibility, fresh holdout. AC context policy fit before test on actual paired computation; no V refit; no new A1.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover original P1-P4 and bound the new research",
            "Current verified 146 source and backup. Resolve selection overhead, strict training guard and computation purchasing; distinguish engineering speedup, local optimization and play strength. All23 lanes; historical P2 preserved.",
        ),
        (
            "R02",
            "Ground constrained auxiliary learning",
            "Achiam et al https://proceedings.mlr.press/v70/achiam17a.html sec5.2 trust regions on policy distributions; do not import their RL performance bound into empirical root loss. Du et al https://scispace.com/papers/adapting-auxiliary-losses-using-gradient-similarity-1b0mxbr80q gradient-similarity adaptive auxiliary loss; Yu et al https://arxiv.org/html/2001.06782v4 conflict projection. https://arxiv.org/html/2404.04174v2 multiobjective line search with convex assumptions; our network nonconvex. Ortega/Braun information-cost principle and Callaway metalevel MDP inherited. Wolfram verified quadratic descent endpoint and inequality.",
        ),
        (
            "R03",
            "Specify costs and state identity",
            "Root loss R empirical training policy+value, A exact auxiliary value-only. Same native first-expansion paid ordinal and typed history. Capture token valid only for actual scratch nonterminal and full raw prior legal set/value; immutable local lifetime. Not hash-as-proof. TL exact fact by typed path; selected full rule replay, exact zero-visit count from node path, no fake visits. Actual clocks and heaptrack isolated process heap peak/calls, not child Rapfi memory.",
        ),
        (
            "R04",
            "Mutate useful failure components",
            "D stable root-only SGD with finite halving; G legacy projection, T strict line search from root base, R relaxed same direction and grid budget rho=.25. U exact value only, X exact value plus raw policy, P hard known support, S .25 soft. J/E paired data and label baselines. Separate BA/XA Adam .01, 48 steps (not compared to SGD as label effect). AC actual cal A/C AH/CH by low/high branching <=32 and lane, measured CPU constraint; no forced activation. V off. TL/LX same records and allocation profile cap256 in seven representative lanes.",
        ),
        (
            "R05",
            "Derive finite constrained controller",
            "Let theta_B be first root-only SGD step from grid {1,1/2,1/4,1/8,0}*eta with R_B<=R_0, d=R_0-R_B>=0. At theta_B use a=grad A, propose theta(alpha)=theta_B-eta*gamma*alpha*a on same scale grid. First feasible with A(theta)<=A_B and R(theta)<=R_B+rho*d (numeric tolerance 1e-7), alpha=0 always feasible. Then R_next<=R_0-(1-rho)d. Strict feasible set subset relaxed; largest feasible scale nondecreasing for fixed state, not guarantee larger A improvement or global optimum. If A L-smooth, step length t<=2/L along -a gives nonincrease; Wolfram quadratic identity. Root-only fallback ensures feasible update. For p soft projection q=p|T known optimal support, q_alpha=(1-alpha)p+alpha q, true value gain alpha(V*-p·v)>=0 and TV=alpha(1-p(T)); KL(q||p)=-ln p(T) if positive. Root training guard not true regret certificate.",
        ),
        (
            "R06",
            "Check assumptions and interpretation",
            "Stable root step no momentum, finite float tolerance and zero-step fallback, actual root/aux forward counts and CPU. Adam BA/XA separate actual preconditioned optimizer; no SGD guarantee transferred. AC empirical constrained policy on finite paired controls, not posterior or certified safe. Fit objective uses actual reference gain and CPU ratio; exact TTT/Hex where feasible, otherwise finite proxy; price from empirical finite feasible search rather than physical thermodynamic parameter. Information processing is driven resource-consuming process, KL dimensionless, utility units for price, no literal FEP/IIT or thermodynamic entropy claim.",
        ),
        (
            "R07",
            "Execute exact rational numerical checks",
            "THEORY147.json 6000 convex quadratic instances with actual grid and root descent bound, 360 optimal support soft identities; not proof of NN generalization.",
        ),
        (
            "R08",
            "Freeze new panels and comparisons",
            "Fresh seeds 64 train/24 fit/24 acceptance/24 test in all23. Actual small NN 48 updates two seeds across thirteen arms, calibration frozen before heldout; BA/XA separately evaluated no mixed optimizer selection. Separate balanced TTT 24 per class per split, actual native B64 labels, previous balanced boards excluded; no general class-balanced Hex/C4 claim. Four NN7 identities, historical X1 actual fixture. Real external engines and actual diagnostic games. AC fit before test, exact/finite references separate, no V or A1 rerun.",
        ),
        (
            "R09",
            "Map theory to code and measured objects",
            "Token at evaluate boundary, validates policy set/value; keep exact OX/LX/TL record parity and selected rule replay. Real heaptrack in fresh cap256 process; no allocator wrapper production. T/R actual root-only and aux line search, separate recorded root budget, number of trials, loss/CPU; model hashes and independent audit. AC live selected arm in test and matched control; selection from frozen policy before decision.",
        ),
        (
            "R10",
            "Seal constructive theory",
            "Bounded derivation and code contract. Deferred full parallel A1 integration, exact/outcome references beyond small games, general Chess960 adapter, broader class balancing, dynamic dual-price controller if data support. No production promotion.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint147.py",
                D / "theory147.py",
                D / "ENGINES147.json",
                D / "DRIFT147.json",
            ]
        if st == "R07":
            fs += [D / "THEORY147.json"]
        commit(st, title, fs)
