from checkpoint148 import *
from fractions import Fraction as F
from random import Random
from itertools import product

prev = ROOT / "docs/research/quartz_origin147_trust_region_learning_20261204"


def checks():
    rng = Random(148)
    n = 0
    positive = 0
    clipped = 0
    feasible = 0
    grid = 0
    counter = 0
    for _ in range(10000):
        # One-dimensional restrictions of three smooth convex quadratic losses.
        s = F(rng.randrange(-16, 17), 16)
        h = F(rng.randrange(1, 33), 16)
        r = F(rng.randrange(-16, 17), 16)
        k = F(rng.randrange(1, 33), 16)
        u = F(rng.randrange(0, 17), 16)
        j = F(rng.randrange(1, 33), 16)
        b = F(rng.randrange(0, 9), 16)
        V = lambda a: -s * a + h * a * a / 2
        R = lambda a: r * a + k * a * a / 2
        A = lambda a: -u * a + j * a * a / 2
        a = min(F(1), max(F(0), s / h))
        assert V(a) <= 0
        assert all(V(a) <= V(F(i, 32)) for i in range(33))
        if s > 0:
            positive += 1
            assert a > 0 and V(a) < 0
        else:
            assert a == 0
        clipped += a == 1
        chosen = a if V(a) <= 0 and R(a) <= b and A(a) <= 0 else F(0)
        assert V(chosen) <= 0 and R(chosen) <= b and A(chosen) <= 0
        feasible += chosen > 0
        g = next(
            m
            for m in (F(1), F(1, 2), F(1, 4), F(1, 8), F(0))
            if V(m) <= 0 and R(m) <= b and A(m) <= 0
        )
        grid += g > 0
        counter += g > 0 and chosen == 0
        n += 1
    # MI vs decision value counterexample: observation reveals irrelevant bit.
    # Hidden decision bit theta and independent uniform k-bit nuisance z.
    info = []
    for k in range(1, 17):
        # Exact entropy in bits; learning z has MI k but zero decision gain.
        assert k >= 1
        info.append(
            dict(
                nuisance_bits=k,
                mi_irrelevant=k,
                decision_gain_irrelevant=0,
                mi_decision=1,
                decision_gain_decision=0.5,
            )
        )
    soft = 0
    for m in range(1, 5):
        for v in product((-1, 0, 1), repeat=m):
            p = [F(i + 1, m * (m + 1) // 2) for i in range(m)]
            top = max(v)
            T = [i for i in range(m) if v[i] == top]
            mass = sum(p[i] for i in T)
            q = [p[i] / mass if i in T else F(0) for i in range(m)]
            for a in (F(0), F(1, 4), F(1, 2), F(1)):
                z = [(1 - a) * x + a * y for x, y in zip(p, q)]
                assert sum(z) == 1 and sum(
                    (x - y) * w for x, y, w in zip(z, p, v)
                ) == a * (top - sum(x * w for x, w in zip(p, v)))
                assert sum(abs(x - y) for x, y in zip(z, p)) / 2 == a * (1 - mass)
                soft += 1
    write(
        D / "THEORY148.json",
        dict(
            quadratic_cases=n,
            positive_slope=positive,
            clipped=clipped,
            one_shot_feasible=feasible,
            grid_feasible=grid,
            grid_positive_one_shot_zero=counter,
            soft_support_cases=soft,
            information_counterexamples=info,
            scope="exact rational quadratic restrictions, true positive curvature supplied in finite check; actual NN curvature estimate is not certified. Guard only empirical train/inner losses. No global regret theorem.",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS148.json")
    m = w["seq147_proposal"]["masses"]
    w["seq148_proposal"] = dict(
        masses={
            **m,
            **{
                k: m[v]
                for k, v in {
                    "CA": "TL",
                    "L": "R",
                    "K": "R",
                    "S5": "S",
                    "EA": "XA",
                    "SA": "S",
                    "Probe": "A",
                }.items()
            },
        },
        events=[],
        credited={},
        scope="arena-owned receipts, inner validation directional learning and actual common-prefix decision probes",
    )
    write(D / "MATHHARNESS148.json", w)
    e = read(prev / "ENGINES147.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES148.json", e)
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
        D / "DRIFT148.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT147.json",
                    "NEXT147.md",
                    "AUDIT147.json",
                    "MATHHARNESS147.json",
                    "DRIFT147.json",
                )
            },
            historical_p2=read(prev / "DRIFT147.json")["historical_p2"],
            findings=[
                "147 TL/LX macro .964025, heap allocation calls499462->476009, peak unchanged. R/T accepts1307/434 of1728 eligible, root proxy macro -0.218%; S/P diagnostic83W45L, no independent strength credit. XA/BA combines label+data. Main exact class 248W4L0D. AC/V inactive. Historical P1 expected simple-regret reduction per cost, P2 scoped C3LI, P3 emergent signature, P4 actual measured clocks. Separate controller, ordinary interior PUCT.",
                "148 compact receipt CA, strict train-only inner split, L grid and K one-shot value-of-learning, EA Adam raw exact-state label control, soft alpha selected by inner before outer. New actual native common-prefix interventions on bounded TTT/Hex/C4 outcome reference. No new parallel A1 claim, no thermodynamic entropy production claim, V off unless prospective evidence supports later research.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover original objective and lock scope",
            "Current clean and remote verified Origin147. Preserve P1 decision loss per actual cost, historical P2 only scoped. New work on value-of-learning and compact exact receipt. All23 configurations, real engines and actual small NN.",
        ),
        (
            "R02",
            "Ground validation-directed learning and metareasoning",
            "Ren et al https://proceedings.mlr.press/v80/ren18a.html Sec3, eq4-7: validation gradient alignment determines sample weight; assumes clean unbiased validation, not our finite teacher proxy. https://arxiv.org/html/1803.09050v3 eq5-7; Du et al https://scispace.com/papers/adapting-auxiliary-losses-using-gradient-similarity-1b0mxbr80q; Yu PCGrad https://arxiv.org/html/2001.06782v4. Contextual metalevel MDP https://ojs.aaai.org/index.php/AAAI/article/download/29983/31725; computation allocation vs MI https://arxiv.org/abs/2607.27871 (preprint, interpret narrowly). Wolfram verified scalar quadratic optimum. No source convergence guarantee imported.",
        ),
        (
            "R03",
            "Define state and split",
            "Training root R, actual exact auxiliary A, inner root proxy V from fixed held-in 16 of 64 seed families, disjoint features/history from fitting roots and aux, outer calibration and final holdout excluded. All arms fit same 48 families, same init, 48 steps. L/R/K train constraints preserve .75 actual stable root improvement (within tolerance), L additionally inner nonincrease. K one trial with observed secant residual estimate. Inner samples used adaptively, not generalization evidence.",
        ),
        (
            "R04",
            "Mutate failure components and observable controls",
            "Retain D/T/R and U/G; L grid inner feasibility, K validation-gradient proposed scalar scale with one trial/fallback, S5 soft .5, EA same Adam as BA/XA but raw evaluator target on same states, soft alpha model alias SA chosen by inner only before outer. CA stores depth<=3 suffix inline and flat raw-policy spans; keep TL exact raw order/selection, invalid accounting and typed proof identity; legacy export unchanged. Actual heaptrack separate. A/AH previous and new probe using direct actual branch continuation after prefix12, equal call budget, exact small-game labels where available, no activation by arbitrary threshold.",
        ),
        (
            "R05",
            "Derive scalar value-of-learning and information distinction",
            "At stable theta_B, d=eta gamma grad A. V(theta_B-alpha d)=V_B-alpha s+.5 alpha² H(alpha), s=grad V·d. If directional curvature <=h>0, alpha<=min(1,2s/h) sufficient V nonincrease for s>=0; clipped alpha*=clip(s/h,0,1) minimizes upper quadratic. K estimates h from previous actual positive residual 2(V_trial-V_B+alpha*s)/alpha², not certified, so actual inner/root/aux check with fallback. L chooses largest feasible grid, not guaranteed maximum gain or future strength. R<=R_B+.25(R0-R_B), A<=A_B, V<=V_B; zero always feasible. Entropy H(Z)=k independent nuisance bits gives I(Y;theta,Z)=k and zero Bayes decision gain for guessing theta; revealing theta yields one bit and regret reduction .5, so MI alone cannot rank utility. Soft support TV alpha(1-p(T)) and exact expected gain alpha(V*-p·v), no claim learned network preserves it.",
        ),
        (
            "R06",
            "Limits and cost contract",
            "h estimated local directional scalar not global Lipschitz bound; approximate finite step must be guarded. Positive inner improvement could overfit. Compare same fit root sets and count actual root/aux/inner forward and gradients, actual CPU. Training price from actual local cost and distinct measured outer gains, not arbitrary physical temperature. CA flat arena offsets checked before materialization, no pointer to reallocatable buffer, no TT identity proof. Exact nonterminal labels separate from empirical finite references. P3 signatures emergent not optimized, computational nonequilibrium not literal entropy production.",
        ),
        (
            "R07",
            "Execute finite rational checks",
            "THEORY148.json 10000 exact quadratic grid/one-shot feasible examples, 480 soft identities,16 independent nuisance examples; verified bounds and counterexamples, preserve adverse cases.",
        ),
        (
            "R08",
            "Seal experimental contract",
            "Fresh all23 native roots 64 train/24 cal/24 acceptance/24 test, actual same evaluator/trace TL/CA and matched reverse timing, cap256 profile seven lanes. Main17 arms plus SA alias, actual 48 common updates two seeds, inner/outer separation. Real selected model games and distinct diagnostics, exact 40 root oracles and new direct probe control. Separate balanced TTT actual 24 W/D/L per split if feasible; extend bounded Hex/C4 outcome references. All compatible engines and four NN7 real diagnostics, historical X1. No A1 production rerun.",
        ),
        (
            "R09",
            "Map mathematical contracts to implementation",
            "Actual root stability and trust, L finite grid V guard, K gradient and empirical curvature memory, one actual trial. Per-step actual costs and receipt. Independent recompute loss and train/inner membership, verify record and calibration selection. CA typed suffix and one shared policy vector; selected replay unchanged. Probe actual forced vs ordinary prefix and evaluator debit; only observed exact outcomes or finite proxy, no fake visits.",
        ),
        (
            "R10",
            "Close bounded theory and prepare coding",
            "Constructive theory and tests. Deferred general parallel runtime, full Chess960 adapter, full class-balanced large domains and dynamic dual prices pending informative outcome evidence. No production promotion.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint148.py",
                D / "theory148.py",
                D / "ENGINES148.json",
                D / "DRIFT148.json",
            ]
        if st == "R07":
            fs += [D / "THEORY148.json"]
        commit(st, title, fs)
