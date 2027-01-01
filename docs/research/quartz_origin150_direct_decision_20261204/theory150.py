from checkpoint150 import *
from fractions import Fraction as F
from random import Random
from itertools import product

prev = ROOT / "docs/research/quartz_origin149_decision_learning_20261204"


def checks():
    rng = Random(150)
    n = 0
    tilt = 0
    strict = 0
    partial = 0
    alias = 0
    no = 0
    worst = 0
    for _ in range(10000):
        m = rng.randrange(2, 7)
        w = [rng.randrange(1, 15) for i in range(m)]
        p = [F(x, sum(w)) for x in w]
        v = [rng.choice((-1, 0, 1)) for i in range(m)]
        mu = sum(x * y for x, y in zip(p, v))
        g = [x * (mu - y) for x, y in zip(p, v)]
        assert sum(g) == 0
        # softmax velocity along negative gradient, exact tangent at alpha=0.
        z = [-a for a in g]
        mz = sum(x * y for x, y in zip(p, z))
        dp = [x * (y - mz) for x, y in zip(p, z)]
        assert -sum(x * y for x, y in zip(dp, v)) == -sum(x * x for x in g)
        strict += any(g)
        n += 1
        # beta=ln 2 exact Gibbs tilt for integer WDL; monotone value by covariance.
        q0 = [x * F(2) ** y for x, y in zip(p, v)]
        q = [x / sum(q0) for x in q0]
        assert sum(q) == 1 and sum(x * y for x, y in zip(q, v)) >= mu
        cov = sum(
            p[i] * p[j] * (v[i] - v[j]) * (F(2) ** v[i] - F(2) ** v[j]) / 2
            for i in range(m)
            for j in range(m)
        )
        assert sum(x * y for x, y in zip(q, v)) - mu == cov / sum(q0)
        tilt += 1
        bs = [
            sorted((rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1)))) for _ in range(m)
        ]
        b = max(range(m), key=lambda i: bs[i][0])
        D0 = [i for i in range(m) if bs[i][1] < bs[b][0]]
        t = p.copy()
        for i in D0:
            t[b] += p[i] / 2
            t[i] -= p[i] / 2
        dx = [a - c for a, c in zip(p, t)]
        upper = sum(x * (u if x >= 0 else l) for x, (l, u) in zip(dx, bs))
        assert upper == -sum(p[i] * (bs[b][0] - bs[i][1]) / 2 for i in D0) <= 0
        assert upper == max(sum(x * y for x, y in zip(dx, z)) for z in product(*bs))
        partial += bool(D0)
        no += not D0
        # Upper bound on regret of stopping: exclude incumbent from challenger max.
        i = rng.randrange(m)
        r = max(0, max((bs[j][1] for j in range(m) if j != i), default=-1) - bs[i][0])
        assert r == max(max(z) - z[i] for z in product(*bs))
        worst += 1
        ids = [rng.randrange(max(1, m // 2)) for _ in range(m)]
        cs = {j: ids.count(j) for j in set(ids)}
        p0 = {j: sum(p[i] for i in range(m) if ids[i] == j) for j in cs}
        means = {j: F(sum(v[i] for i in range(m) if ids[i] == j), cs[j]) for j in cs}
        u = sum(p0[j] * means[j] for j in cs)
        assert u == sum(p0[j] / cs[j] * x for j, x in zip(ids, v))
        alias += 1
    write(
        D / "THEORY150.json",
        dict(
            gradient_cases=n,
            strict_gradient_cases=strict,
            gibbs_tilt_cases=tilt,
            strict_dominance_cases=partial,
            no_dominance_cases=no,
            stop_box_cases=worst,
            action_alias_cases=alias,
            scope="exact rational softmax tangent, integer WDL Gibbs tilt beta ln2, all interval vertices, robust dominance and stopping bound. No global nonlinear network or final MCTS monotonicity theorem.",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS150.json")
    m = w["seq149_proposal"]["masses"]
    w["seq150_proposal"] = dict(
        masses={
            **m,
            **{
                k: m[v]
                for k, v in {
                    "LE": "DV",
                    "DG": "M",
                    "DT": "S",
                    "DX": "M",
                    "H2": "H",
                    "PROOF150": "Probe",
                    "ROUTE150": "AC",
                    "PRICE150": "COST_H",
                    "DG_COST": "COST_K",
                }.items()
            },
        },
        events=[],
        credited={},
        scope="direct decision gradient, entropy tilt, lean evidence, genuine resource bounded interventions",
    )
    write(D / "MATHHARNESS150.json", w)
    e = read(prev / "ENGINES149.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES150.json", e)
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
    hist = {}
    for cycle, slug in ((148, "value_learning"), (149, "decision_learning")):
        d = (
            ROOT.parent
            / f"quartz_origin{cycle}_{slug}_run_20261204"
            / f"VALUE{cycle}.jsonl"
        )
        t = (
            ROOT
            / "docs/research"
            / f"quartz_origin{cycle}_{slug}_20261204"
            / f"TRAIN{cycle}.json"
        )
        assert sha(d) == read(t)["value_sha"]
        hist[str(cycle)] = dict(path=str(d), sha=sha(d))
    write(
        D / "DRIFT150.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT149.json",
                    "NEXT149.md",
                    "AUDIT149.json",
                    "MATHHARNESS149.json",
                    "DRIFT149.json",
                )
            },
            historical_trials=hist,
            historical_p2=read(prev / "DRIFT149.json")["historical_p2"],
            findings=[
                "149 DV/CA macro .96718 and actual allocations594812->585229, no peak reduction. H alias all23, M only TTT/C4 distinct, actual6W6L4D vsK. Prior regret K/M C4 1.025224/1.024936, TTT .397555/.397714. 288 exact probes,97 active matched no regret gain. S/P87W48L5D diagnostic, selected D/R6W10L. EA/XA same-state Adam comparison. Original P1 actual simple regret per cost, P2 historical scoped C3LI, P3 emergent GM signatures, P4 actual cost. Root metacontroller separate from standard interior PUCT.",
                "150 direct decision gradient or Gibbs tilt on actual fit-only exact/partially certified values with finite paired guard. H2 family/trajectory conditional net proxy with actual prior train logs. LE explicit lean ABI and count-only legacy path. Real resource-bounded stop, ordinary, challenger and proof alternatives, freeze route before fresh test; preserve no-buy control. Same original game semantics and all23 actual small model runs. No new production parallel/P2 claim.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Lock historical thesis and actual research scope",
            "Verified Origin149 local/remote; P1 decision improvement per resource, P2 historical scope, P3 emergent signatures, P4 actual clocks. Continue bounded fresh experiments on all23 configurations, not another sprawling module copy.",
        ),
        (
            "R02",
            "Ground policy gradients, entropy and computation value",
            "Ciosek/Whiteson JMLR21 (2020) https://jmlr.org/papers/v21/18-012.html Observation12 discrete softmax sum over actions: use fixed certified minimax vector, not an on-policy critic theorem. Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html Definition4 and Proposition2 Bayesian regret; expected effect of computation rather than cumulative bandit regret. Peters/Muelling/Altun REPS https://doi.org/10.1609/aaai.v24i1.7727 relative entropy constraint, use single-state exact Gibbs variational identity. Tolpin/Shimony https://arxiv.org/abs/1207.5536, Hay/Russell SciSpace https://scispace.com/papers/metareasoning-for-monte-carlo-tree-search-416hcnpkdg. Wolfram differentiated three-action softmax, residual {0,0,0}. No imported convergence claim.",
        ),
        (
            "R03",
            "Define decision losses and costs",
            "True root-perspective WDL v_a in [-1,1]; distribution p from softmax over unique native action ids, uniform split for aliases. Fixed-state regret max v-p dot v. For partial sound interval use strict dominance transfer and paired robust upper bound from149, do not fabricate unobserved v. Fit roots and selected exact internal states, inner/outer disjoint. Cost CPU ns, wall, evaluator debit, paid proof nodes separated.",
        ),
        (
            "R04",
            "Mutate retained candidates",
            "DG direct expected regret gradient on exact fit rows and CE toward safe transfer on partial rows; DT entropic exact tilt beta ln2 and safe partial transfer; DX combine DG with exact value auxiliary. Stable root step + finite rho=.25 guard, actual fit and informative inner paired regret upper<=tol. K/M retained, H2 family-conditioned historical net-proxy gate; E/X/EA/XA and soft candidates. LE count-only legacy summary (full expansion target preserved, explicitly absent old interior payload). Search P0 stop at prefix, PO ordinary <=4 new physical calls, PT challenger <=4 calls, PP bounded actual proof <=96 nodes, PH proof then ordinary; same initial actual prefix. Fit route from prestate gap strata on independent exact calibration, acceptance can veto; no oracle at runtime.",
        ),
        (
            "R05",
            "Derive direct gradient and entropic tilt",
            "R=vmax-p dot v. dR/dz_i=p_i(mu-v_i), sum=0; along -grad_z R derivative=-||grad R||^2. For shared theta, same identity with J^T g; finite step actual line search, not coordinate-wise guarantee. Gibbs q_i=p_i exp(beta v_i)/Z maximizes q dot v-beta^-1 KL(q||p) on support of p since objective=beta^-1(log Z-KL(q||q_beta)). d E_q[v]/d beta=Var_q(v)>=0. Partial strict transfer delta_j from j with U_j<L_b yields worst regret change <=-sum delta_j(L_b-U_j). If no strict dominance or exact variation, abstain. Native action-index alias value is average among typed moves uniformly split, exact gradient on this restricted policy class. Box regret of stopping at b = max(0,max_j!=b U_j-L_b), tight independent endpoints. If zero, no more computation can improve decision under certified model, although runtime may still be spent. No synthetic visits.",
        ),
        (
            "R06",
            "Check hypotheses and calibration",
            "Exact regret gradient only fixed-state known values, not whole MCTS argmax or future generalization. Partial safe target does not imply arbitrary NN step safe, actual paired bound check. Mean bound over fit/inner informative subsets, not every state. H2 uses 148/149 actually attempted K proposals, chronological fit/calibration on whole trajectory groups. Conditional empirical gain minus priced measured whole-step cost is conservative proxy, not marginal trial cost or future regret; OOD fallback K. No posterior or exchangeability guarantee for small correlated samples. Resource cap evaluator calls not visits; include proof cost, no subset-only match claims. Gibbs is information geometry not physical entropy production or biological FEP.",
        ),
        (
            "R07",
            "Execute exact arithmetic and independent CAS checks",
            "10,000 rational examples: gradient tangent, exact exponential tilt beta ln2, strict dominance transfer, box stop regret and action alias identity. Wolfram separate symbolic residual; retain degeneracy cases.",
        ),
        (
            "R08",
            "Freeze bounded experiment",
            "Fresh all23 train/calibration/acceptance/test; actual native B,DV,LE, reverse DV/LE timings; actual trained B/Q inference and paired games. Smaller bounded panel than149 to prioritize direct gradient and broader outcome probes. All compatible actual engines and four NN7 pilots. Exact small-domain probe stratification by requested late plies, separate calibration/acceptance/test, compare all rows and independently informative subset, no posthoc matching. Additional exact balanced late domain training when sufficient actual classes.",
        ),
        (
            "R09",
            "Map formulas to implementation",
            "Refactor existing opt-in research module in new worktree with new --hetero150 entry, no copy of all previous code; old CLI behavior preserved. LE count-only legacy replay and explicit schema, migrate learner consumer and validate DV/LE expansion parity. Direct gradients actual torch, measured trial ledger, H2 frozen empirical model, native purchase cap/route actual action. Independently replay exact facts/decision labels and numerical outputs. Historical mass typed updates only new evidence.",
        ),
        (
            "R10",
            "Close theory and bound coding tasks",
            "Proceed actual code. Deferred general production parallel scratch and generalized Chess960 adapter; native subagents unavailable. Do not infer strength from prediction loss. Report any reference or runtime failures and all stagewise backups.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint150.py",
                D / "theory150.py",
                D / "ENGINES150.json",
                D / "DRIFT150.json",
            ]
        if st == "R07":
            fs += [D / "THEORY150.json"]
        commit(st, title, fs)
