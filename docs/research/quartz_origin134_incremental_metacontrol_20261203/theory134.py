from checkpoint134 import *
import itertools, random


def init():
    w = read(D / "MATHHARNESS134.json")
    prev = w["seq133_proposal"]["masses"]
    w["seq134_proposal"] = dict(
        masses={k: prev["W"] for k in ("B", "W", "H", "WH")},
        parent="seq133_proposal.W",
        scope="repair proposals only, no performance credit from theory",
        credited={},
        events=[],
    )
    write(D / "MATHHARNESS134.json", w)


def tests():
    # Every valid alternating placement has a unique inverse from ordered masks.
    m = {}
    for cells in itertools.product(range(3), repeat=8):
        a = sum(1 << i for i, x in enumerate(cells) if x == 1)
        b = sum(1 << i for i, x in enumerate(cells) if x == 2)
        na, nb = a.bit_count(), b.bit_count()
        if na not in (nb, nb + 1):
            continue
        o = (a, b) if na == nb else (b, a)
        assert m.setdefault(o, (a, b)) == (a, b)

    # Join all permutations of local miss, derived fact and direct fact.
    def merge(x, y):
        if x is None:
            return y
        if y is None:
            return x
        if x[0] is None:
            return y if y[0] is not None else x
        if y[0] is None:
            return x
        assert x[0] == y[0]
        return x[0], min(x[1], y[1])

    n = 0
    for v in (-1, 0, 1):
        s = [None, (None, 1), (v, 2), (v, 3)]
        for p in itertools.product(s, repeat=4):
            z = None
            for x in p:
                z = merge(z, x)
            for q in itertools.permutations(p):
                y = None
                for x in q:
                    y = merge(y, x)
                assert y == z
            n += 1
    # Cache invalidation on ranked DAG, including mutations that do not change bounds.
    r = random.Random(134)
    checks = 0
    stopped = 0
    for _ in range(300):
        N = 12
        ch = [[] for i in range(N)]
        parents = [set() for i in range(N)]
        bounds = [(-1, 1)] * N
        memo = {}

        def need(k, g, c):
            if (k, g) in c:
                return c[k, g]
            l, u = bounds[k]
            v = (
                1000000
                if not l <= g <= u
                else 0
                if l == u
                else 1
                if not ch[k]
                else min(need(x, -g, c) for x in ch[k])
                if g == 1
                else min(1000000, sum(need(x, -g, c) for x in ch[k]))
            )
            c[k, g] = v
            return v

        # OR min implementation evaluates all children, unlike short-circuit any.
        def invalid(k):
            nonlocal stopped
            todo = [k]
            while todo:
                x = todo.pop()
                if (x, -1) not in memo and (x, 1) not in memo:
                    stopped += 1
                    continue
                memo.pop((x, -1), None)
                memo.pop((x, 1), None)
                todo.extend(parents[x])

        for j in range(30):
            k = r.randrange(N)
            if k < N - 1 and not ch[k] and r.random() < 0.65:
                ch[k] = r.sample(list(range(k + 1, N)), r.randint(1, min(N - k - 1, 3)))
                for c in ch[k]:
                    parents[c].add(k)
                invalid(k)
            elif bounds[k] == (-1, 1):
                bounds[k] = r.choice([(-1, 0), (0, 1), (-1, -1), (0, 0), (1, 1)])
                invalid(k)
            for _ in range(4):
                i = r.randrange(N)
                g = r.choice([-1, 1])
                assert need(i, g, memo) == need(i, g, {})
                checks += 1
            assert all(need(i, g, {}) == v for (i, g), v in memo.items())
    write(
        D / "THEORY134.json",
        dict(
            ordered_mask_states=len(m),
            join_products=n,
            cache_mutation_checks=checks,
            pruned_invalidation_steps=stopped,
            seed=134,
            scope="finite synthetic DAG/ordered masks; not game strength",
        ),
    )


if __name__ == "__main__":
    init()
    anchors = {}
    for s in [
        "15f3a198:docs/CONTROLLER_NOTES.md",
        "15f3a198:docs/QUARTZ_THEORY.md",
        "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
        "3bcaa435:docs/legacy/mcts_study/v2.0/quantum-theory-foundations-v2.md",
        "7241ad0c:docs/THESIS.md",
    ]:
        anchors[s] = git("rev-parse", s)
    write(
        D / "DRIFT134.json",
        dict(
            anchors=anchors,
            base=BASE,
            findings=[
                "Initial what/when controller distinct from PUCT and parallelism; W/H modify computational substrate only.",
                "P1 target remains expected posterior decision regret reduction per paid cost; exact robust intervals are not a posterior.",
                "P2 original A1 >=30% NN/move at noninferiority remains unchanged, no claim from semantic parity.",
                "P3 grandmaster signatures emergent, not fitted; P4 measure actual CPU separately.",
                "Information-theoretic legacy explicitly rejects physical thermodynamic identification. Gibbs weighting is a search proposal, FEP epistemic/instrumental separation is analogy, no literal IIT Phi.",
            ],
        ),
    )
    steps = [
        (
            "R01",
            "Freeze repair question and original thesis",
            """Origin133 paid 280/449 versus 449/449 logical; warm CPU ratio 1.0112, shadow probe wall 1.289 vs 0.628 ms, planner 4.586 ms. Repair W134 lazy ordered mask proof index and H134 cached structural obligations, separately and combined; W133 mode18 baseline. Preserve actual NN/visit debits, no recredit, no claim of original P2. Scope free 7x7 connect-four, fixed model and legal alternating placement. Drift anchors in DRIFT134.json. Native subagent not exposed; serial fallback.""",
        ),
        (
            "R02",
            "Bind prior evidence and primary literature",
            """Hay et al. 2012 https://proceedings.mlr.press/r10/hay12a.html Bayesian selection metalevel reward is terminal, not cumulative. Sezener & Dayan 2020 https://proceedings.mlr.press/v124/sezener20a.html static/dynamic computation values depend on posterior and assumptions; do not substitute structural min/sum. Sezener 2018 https://arxiv.org/html/1811.03035 eqs 15–19 define optimal BSR=E max Q−max E Q. Gao 2021 https://arxiv.org/abs/2102.04907 section 2.4 shows double counting in game DAG; arbitrary DAG true proof number NP-hard, not a result for this game's restricted family. Friston et al. 2015 https://pubmed.ncbi.nlm.nih.gov/25689102/ extrinsic/epistemic split motivates separate regret/novelty diagnostics, not claiming FEP equivalence. Reuse 121 deterministic miss cache, 124 resumable frontier, 130 exact graph, 133 warm/root path and negative overhead result.""",
        ),
        (
            "R03",
            "Align exact key quotient and proof semantics",
            """For alternating free placements, black/white counts differ by 0 or 1. Ordered side-to-move masks (a,b) determine absolute colored masks: equal counts -> black to move; unequal -> white, so black=b. History-sensitive neural state key is not quotiented. Monotone colored containment for descendants is automatic for every legal frontier query. Tag domain absent, classifier miss, derived singleton, direct singleton; miss is a known deterministic classifier observation, not an exact game value. Exact facts must agree; direct wins provenance tie. No probabilistic independence assumed.""",
        ),
        (
            "R04",
            "Construct W H and WH alternatives",
            """W: incremental ordered-mask index, fresh local memo, consult on query not by eagerly filtering graph. H: persistent memo of (strict key,endpoint) values, invalidate reverse dependency ancestors after topology or bound change; omit sorting by selecting same deterministic argmin. WH: combine both. B: eager W133 unchanged. P134, K134, L134,N134 remain prospective; retain pruning and conditional complementarity but do not force extra proof. Information-theoretic decision relevance vs repeated deterministic observation: H(Y|known rule fact)=0; observing again changes no information, but proof computation still consumes CPU. Shared leaf obligations are not additive unique work (IIT-inspired overlap diagnostic only).""",
        ),
        (
            "R05",
            "Derive cache equivalence and dependency invalidation",
            """Theorem W: for valid query masks x, all strict graph keys mapping to x have identical colored masks; if x descends from target then each is in eager seed domain. Pointwise join J over aliases equals eager seed value (absent identity, miss < exact; consistent exact direct preferred). Associative, commutative, idempotent on consistent facts. Monotone bounds ensure an index insertion never retracts a valid fact; direct tags immutable. Thus induction on frontier queries gives identical classified value, provenance kind, logical/paid trace and resulting intervals. Theorem H: structural n(k,g)=INF if g outside interval, zero if exact, 1 if unexpanded, min over -g children for g=+1, saturated sum for g=-1. Ranked DAG ensures unique recurrence. Cached n depends on its own bounds/topology and all child values only in expanded nonexact branch. Invalidate changed node and cached reverse ancestors. If neither endpoint cached at a node, no cached ancestor depending through it can be validly present: a dependent evaluation computed every child, and previous invalidations preserve closure. Recomputing on demand therefore equals fresh recursion. Bound changes and topology changes each trigger invalidation even if interval unchanged. Deterministic min-by-key equals sorting by (n,key) or (INF-n,key). Complexity W update amortized hash O(1) per changed tag, query O(1) expected; H affected cached cone O(Vc+Ec), not unconditional speedup. Costs at insertion must be charged.""",
        ),
        (
            "R06",
            "Check adversarial assumptions and decision theory",
            """Shared transposition with two parents: one paid query may affect both, but min/sum counts path obligations, not unique work. Refine exact through all parents, invalidate topology even if no value tightened. Empty index/miss/exact, tie order, alias direct-vs-derived, conflicting exact values are critical. For robust regret R=min_i max(0,max_{j≠i}U_j−L_i), any nested interval refinement cannot increase each bound or its min. Bayesian posterior value of computation is different: E[max E(theta|Y)]−max E(theta) >=0 by Jensen, tower property. Cached repeated deterministic observations have zero marginal epistemic value conditional on full knowledge. Budget savings create opportunity for later decisions, not guaranteed quality. Wolfram checked monotonic two-arm bound inequality; not a proof of efficiency.""",
        ),
        (
            "R07",
            "Execute finite exact quotient and invalidation tests",
            "Finite tests in THEORY134.json: inverse ordered masks, provenance join permutation invariance, randomized ranked graph mutation versus uncached exact recurrence. All-child evaluation is necessary for cached dependency closure. Synthetic tests do not measure real game strength.",
        ),
        (
            "R08",
            "Admit bounded repair mutations",
            "Admit W/H/WH to opt-in matched semantic test. Exact parity includes recommendation, visits, model rows, path, bounds, query kinds and provenance; new telemetry may differ, timing not semantic identity. Negative results remain in ledger; no production default or P2 promotion.",
        ),
        (
            "R09",
            "Freeze math-to-code bridge",
            "Controller index updated at register, propagate and refine; Frontier119 optional shared immutable index plus local memo; drop handle before mutate. H cache reused by plan133; invalidate reverse parents on changed bounds or child registration. Independent Python eager reference compares actual query trace; do not compute eager seeds in native W. Separate index entry count from eager filtered count. B16/32/64 matched histories, same frozen evaluator, repeated counterbalanced order; account whole request wall and process CPU. Baseline remains mode18.",
        ),
        (
            "R10",
            "Close theory with executable coding handoff",
            "R1–R10 finite model verification and theoretical invariants preserved; independent native validation still required. Next C1 freeze fixture panels and caps, C2 code sites, C3 numeric invariants, C4 red then C5 feature, C6 targeted Rust tests, C7 paired actual search, C8 repeat/cost, C9 audit, C10 verified backup and next decision. No new strength result or noninferiority claim.",
        ),
    ]
    for stage, note, body in steps:
        if stage == "R07":
            tests()
        files = [md(stage + ".md", body)]
        if stage == "R01":
            files += [D / "DRIFT134.json", D / "theory134.py", D / "checkpoint134.py"]
        if stage == "R07":
            files += [D / "THEORY134.json"]
        commit(stage, note, files)
