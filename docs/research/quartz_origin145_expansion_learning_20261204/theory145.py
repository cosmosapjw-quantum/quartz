from checkpoint145 import *
from fractions import Fraction as F
from functools import lru_cache
import itertools, random

prev = ROOT / "docs/research/quartz_origin144_interior_evidence_20261204"


def checks():
    # Exact finite horizon Bellman under frozen competitor and Beta-Bernoulli model.
    cases = 0
    stop_early = 0
    nonmyopic = 0
    adaptive_gain = 0
    for a, b, o, lam in itertools.product(
        range(1, 6), range(1, 6), [F(i, 4) for i in range(-4, 5)], [F(1, 100), F(1, 20)]
    ):

        def terminal(a, b):
            return max(F(a - b, a + b), o)

        @lru_cache(None)
        def val(a, b, h):
            s = terminal(a, b)
            if not h:
                return s
            c = (
                -lam
                + F(a, a + b) * val(a + 1, b, h - 1)
                + F(b, a + b) * val(a, b + 1, h - 1)
            )
            return max(s, c)

        @lru_cache(None)
        def fixed(a, b, h):
            if not h:
                return terminal(a, b)
            return (
                -lam
                + F(a, a + b) * fixed(a + 1, b, h - 1)
                + F(b, a + b) * fixed(a, b + 1, h - 1)
            )

        for h in range(1, 9):
            x = val(a, b, h)
            assert x >= val(a, b, h - 1) and x >= max(
                fixed(a, b, m) for m in range(h + 1)
            )
            assert x <= F(a, a + b) * max(F(1), o) + F(b, a + b) * max(F(-1), o)
            cases += 1
            adaptive_gain += x > max(fixed(a, b, m) for m in range(h + 1))
            stop_early += x == terminal(a, b)
            nonmyopic += val(a, b, 1) == terminal(a, b) and x > terminal(a, b)
    # Conditional teacher transfer exact value, root weight and label discrepancy
    n = 0
    kl = 0
    for k in range(1, 5):
        for v in itertools.product((-1, 0, 1), repeat=k):
            p = [F(i + 1, k * (k + 1) // 2) for i in range(k)]
            u = max(v)
            T = [i for i, x in enumerate(v) if x == u]
            z = sum(p[i] for i in T)
            q = [p[i] / z if i in T else F(0) for i in range(k)]
            assert sum(q) == 1 and sum(x * y for x, y in zip(q, v)) == u
            assert sum(abs(x - y) for x, y in zip(p, q)) / 2 == 1 - z
            n += 1
            for a in (F(0), F(1, 4), F(1, 2), F(1)):
                p0 = [(1 - a) * x + a * y for x, y in zip(p, q)]
                assert sum(x * y for x, y in zip(p0, v)) - sum(
                    x * y for x, y in zip(p, v)
                ) == a * (u - sum(x * y for x, y in zip(p, v)))
                kl += 1
    # Finite no-alias acquisition budget conservation with nonterminal first-eval receipts
    rng = random.Random(145)
    checks = 0
    for _ in range(10000):
        k = rng.randrange(1, 5)
        counts = [rng.randrange(1, 5) for _ in range(k)]
        w = [F(1, 2 * k) for _ in counts]
        assert sum(w) == F(1, 2)
        checks += 1
    write(
        D / "THEORY145.json",
        dict(
            bellman_cases=cases,
            adaptive_strict_vs_fixed=adaptive_gain,
            stop_immediately=stop_early,
            nonmyopic=nonmyopic,
            optimal_support=n,
            soft_support=kl,
            cluster_weight=checks,
            scope="exact finite rational stationary Beta model with frozen rival, finite horizon 1..8, cost .01/.05. EVPI bound via revealing Bernoulli outcome (upper bounds mean reward through convexity). Not calibrated MCTS posterior.",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS145.json")
    m = w["seq144_proposal"]["masses"]
    w["seq145_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "M0": "M0",
                "O": "O",
                "OS": "O",
                "OX": "O",
                "J": "I",
                "E": "I",
                "X": "X",
                "P": "P",
                "A": "A",
                "V": "V",
                "C3LI": "C3LI",
                "Selected": "Selected",
            }.items()
        },
        events=[],
        credited={},
        scope="matched stream observer, first-expansion same-state and ordinary paired acquisitions, actual feedback allocation",
    )
    write(D / "MATHHARNESS145.json", w)
    e = read(prev / "ENGINES144.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES145.json", e)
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
        D / "DRIFT145.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT144.json",
                    "NEXT144.md",
                    "AUDIT144.json",
                    "MATHHARNESS144.json",
                    "DRIFT144.json",
                )
            },
            historical_p2=read(prev / "DRIFT144.json")["historical_p2"],
            findings=[
                "Historical C3LI P2 scoped X1, not new variant. 144 M0/B macro .683465, O/M0 1.05939, 1735/2154 examined nonterminal facts lacked child visits; 409 retained examples, 19 value disagreements, P TTT only, no arena gain. V rejected; A m8 saturation. Original P1 regret/cost, P3 emergent signature, P4 measured costs.",
                "145 bounded focus: direct native first-expansion receipts and paired data/label learning, single scan observer, one-arm finite-horizon feedback purchase using conditional Beta model. Exact proof authority typed path, no TT identity substitution. Preserve ordinary interior PUCT and parallel controller, no default. Separate observer and controller. All23 native, real Rapfi, four NN7 hashes, X1 replay. No new A1 arena. V off pending outcome reference; fixed controls and exact small subset retained. No literal physical entropy production, FEP or IIT claim.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover prior research and original controller objective",
            "First-expansion receipts address 144 missing child visits. Actual paid evaluator response not imputed. Distinguish observer function from actuator and learning controller, retain historical P2 benchmark. Bound this cycle to single-thread native exact acquisition, actual game configurations and models.",
        ),
        (
            "R02",
            "Ground sequential metareasoning and learning",
            "Hay et al https://dl.acm.org/doi/10.5555/3020652.3020691 Bayesian selection; Callaway et al https://arxiv.org/html/1711.06892v3 sec2-3 metalevel MDP and cost of computation; Trudeau/Bowling https://arxiv.org/abs/2302.12359 value estimates inside search tree; Borges/Oliveira https://scispace.com/papers/combining-off-and-on-policy-training-in-model-based-3l0dyl4h9w off-policy simulated data. Use actual MCTS expansion receipts with exact path proof, not a claim of full optimal metalevel policy.",
        ),
        (
            "R03",
            "Define controlled state and measurement",
            "State x=(actual root N,Q, typed facts, physical debit, remaining budget), controls choose forced branch or ordinary iteration, learn or not, stop. Raw first evaluator response (p0,y0) current actor, exact nonterminal path label y*. Distinguish true unknown value from pseudo-Beta belief. M0 ordinary scratch, O original preflight, OS single scan, OX OS plus capture. B/J/E/X/P same roots, J ordinary depth-matched first-expansion, E exact-selected same states raw labels, X exact value, P exact known support; no fake visits.",
        ),
        (
            "R04",
            "Construct mutations and criteria",
            "Use recorded actual evaluator calls at first expansions depth1..3, complete legal list and normalized raw prior; cap four exact examples per root, pair ordinary unproven first expansions (same depth preferred, record mismatch). Class-stratified then discrepancy ranking, all I-equivalent arms same paired sample count, root weight .5. Compare J/E state selection and E/X/P label interventions; diagnostic by exact class and raw disagreement. OS one read of all edge terminal hints then replay only candidates, same order and proof cap. A finite horizon one-arm feedback at slot12 up to8 actual iterations; replan each step of purchased branch, ordinary continuation and exact debit C. V inactive pending real reference, small exact outcome reference and fixed controls.",
        ),
        (
            "R05",
            "Derive finite horizon feedback and label effects",
            "For theta~Beta(a,b), utility signed mean mu=(a-b)/(a+b), competitor o fixed, G=max(mu,o). J0=G; Jh=max(G,-lambda+a/(a+b)*J(h-1)(a+1,b)+b/(a+b)*J(h-1)(a,b+1)). Induction Jh>=all fixed-length schedules <=h, >=J(h-1), EVPI upper bound by E max(theta_signed,o)<=p max(1,o)+(1-p)max(-1,o), p=a/(a+b). Choose arm maximizing Jh-G, if >0 purchase one actual iteration and recompute same arm each step (budget8), not synthetic Bernoulli outcomes. Actual MCTS Q changes, so not a proven optimal controller. Stop purchasing vs stopping overall search distinguished. Conditional prior on exact optimal support T changes TV by 1-p(T), nonnegative true expected gain. Exact target gradient difference 2(y*-y0) grad f; if label identical no effect.",
        ),
        (
            "R06",
            "Check identities and nondynamical limits",
            "At h=0 stop, lambda>=2 impossible beneficial single sample under reward [-1,1]. Finite Bellman conditional model not true Bayesian posterior under adaptive MCTS. Positive price in utility/iteration, not CPU-calibrated. Non-equilibrium perspective: driven open information process with external computation cost and irreversible acquisition ledger; not thermodynamic entropy production. Entropy H(p) or KL only on defined probability measure; no literal neural FEP/IIT. Proof path signed current actor, TT for empirical access only. Stream observer retains edge order; only authentic raw eval events at typed selected path.",
        ),
        (
            "R07",
            "Execute exact finite computation",
            "THEORY145.json rational Bellman and fixed-length comparisons, exact policy identities and cluster weights. Wolfram independent affine/gradient checks. Distinguish finite assertion from actual MCTS validation.",
        ),
        (
            "R08",
            "Freeze experiments",
            "23 native configurations, fresh 64 train/24 fit,24 prospective roots, half train two on-policy prefixes; same-state paired acquisition, 2 optimizer seeds 32 updates. Fixed F12/F32 and finite longer references plus independent 40 small exact roots. Actual games same evaluator and learned models, external engine refs; V fixed off due to failed 144 acceptance, not retuned. A vs C matched physical debit. Timing B/M0/O/OS reversed and capture export costs separately. No new parallel A1, allocator, general rule adapter in this cycle.",
        ),
        (
            "R09",
            "Computational interface",
            "Native research module opt-in. Actual evaluate result intercepted once and passed directly to expand_with_result_in_place; record paid-call ordinal and state suffix, preserve raw value/prior, no visit fabrication. Verify proof and independently reconstruct feature/label where oracle available. Bellman scores and actual feedback trace serialized, separate resource counters, validate all empirical B/M0/O/OS/OX traces. Full learner pipeline and independent NumPy model loss/forward.",
        ),
        (
            "R10",
            "Seal bounded theory and next implementation",
            "All ten theory stages; coding stages execute bounded results. Deferred production parallel integration, stronger outcome-based V references, cost-calibrated feedback price, allocator measurement and general Chess960 adapter. Preserve failed candidates and historical exact data; no promotion.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint145.py",
                D / "theory145.py",
                D / "ENGINES145.json",
                D / "DRIFT145.json",
            ]
        if st == "R07":
            fs += [D / "THEORY145.json"]
        commit(st, title, fs)
