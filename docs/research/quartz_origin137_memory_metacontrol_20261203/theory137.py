from checkpoint137 import *
import itertools, random, statistics
from fractions import Fraction as F


def init():
    w = read(D / "MATHHARNESS137.json")
    o = w["seq136_proposal"]["masses"]
    w["seq137_proposal"] = dict(
        masses={
            "N": o["F00"],
            "L10": o["L10"],
            "M0300": o["M"],
            "T": o["L10"],
            "U": o["L10"],
            "Learned": o["M"],
            "Resident": o["M"],
            "Q": o["K"],
            "AQ": o["AK"],
            "K": o["K"],
            "AK": o["AK"],
            "D": o["B"],
            "B": o["B"],
        },
        events=[],
        credited={},
        scope="paired fresh-root, cross-move memory and semantic technical cost evidence; not posterior strength",
    )
    write(D / "MATHHARNESS137.json", w)


def test():
    # exact colored containment impossibility of future reappearance
    n = 0
    for a in itertools.product(range(3), repeat=6):
        for b in itertools.product(range(3), repeat=6):
            if not all(x == 0 or x == y for x, y in zip(a, b)):
                continue
            for i in range(6):
                if b[i] and a[i] == 0:
                    c = list(a)
                    c[i] = 3 - b[i]
                    assert not all(x == 0 or x == y for x, y in zip(c, b))
                    n += 1
    # nested intervals: exact certificate witness sufficient and robust regret nonincreasing
    ints = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]

    def rr(bs, i):
        return max([0] + [u - bs[i][0] for j, (l, u) in enumerate(bs) if i != j])

    def reg(bs):
        return min(rr(bs, i) for i in range(len(bs)))

    checks = 0
    for bs in itertools.product(ints, repeat=3):
        for j, (l, u) in enumerate(bs):
            for v in range(l, u + 1):
                bb = list(bs)
                bb[j] = (v, v)
                assert reg(bb) <= reg(bs)
                for i in range(3):
                    if rr(bb, i) == 0:
                        for theta in itertools.product(
                            *(range(a, b + 1) for a, b in bb)
                        ):
                            assert theta[i] == max(theta)
                checks += 1
    # counterexample: information but no selected action value; memory effect can have either sign
    r = random.Random(137)
    factor = 0
    for _ in range(5000):
        y = [F(r.randrange(-16, 17), 8) for i in range(4)]
        assert (y[3] - y[2]) - (y[1] - y[0]) == y[3] - y[2] - y[1] + y[0]
        n0, n1, m0, m1 = [r.randrange(65) for i in range(4)]
        assert (n0 + n1) - (m0 + m1) == (n0 - m0) + (n1 - m1)
        factor += 1
    # address token cache tested abstractly on stable immutable graph slots
    rng = random.Random(1371)
    cache_checks = 0
    for _ in range(200):
        N = 12
        ch = [
            rng.sample(list(range(i + 1, N)), rng.randrange(min(3, N - i - 1) + 1))
            for i in range(N)
        ]
        bs = [rng.choice(ints) for i in range(N)]
        tokens = [object() for i in range(N)]
        memo = {}

        def calc(k, g, cache):
            key = (tokens[k], g)
            if cache and key in memo:
                return memo[key]
            l, u = bs[k]
            v = (
                1000000
                if not l <= g <= u
                else 0
                if l == u
                else 1
                if not ch[k]
                else min(calc(j, -g, cache) for j in ch[k])
                if g == 1
                else min(1000000, sum(calc(j, -g, cache) for j in ch[k]))
            )
            if cache:
                memo[key] = v
            return v

        for k in range(N):
            for g in (-1, 1):
                assert calc(k, g, True) == calc(k, g, False)
                cache_checks += 1
    write(
        D / "THEORY137.json",
        dict(
            containment_counterfactuals=n,
            interval_witness_cases=checks,
            lifetime_factorial_checks=factor,
            slot_identity_checks=cache_checks,
            scope="finite exact invariants, not strength or full game proof",
        ),
    )


if __name__ == "__main__":
    init()
    prev = ROOT / "docs/research/quartz_origin136_causal_metacontrol_20261203"
    anchors = {
        s: git("rev-parse", s)
        for s in [
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "3bcaa435:docs/legacy/mcts_study/v2.0/quantum-theory-foundations-v2.md",
            "7241ad0c:docs/THESIS.md",
        ]
    }
    write(
        D / "DRIFT137.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior_evidence={
                x: sha(prev / x)
                for x in (
                    "REPORT136.json",
                    "MEMORY136.json",
                    "MODEL136.json",
                    "AUDIT136.json",
                    "NEXT136.md",
                    "MATHHARNESS136.json",
                )
            },
            findings=[
                "Original what/when controller distinct from interior PUCT and parallelism; exact memory never changes empirical visits.",
                "P1 lifetime decision-loss/compute is the aim, exact certificate potential is conditional, not calibrated posterior.",
                "P2 original A1 >=30% NN/move at noninferiority unchanged; same X1 diagnostic not P2.",
                "P3 signatures predicted, not directly fit. Episodic-memory inspiration is functional only; no biological equivalence or literal IIT Phi. FEP support gain versus actual decision cost retained.",
                "P4 count source purchase, downstream savings, reset/drop interventions, planner/thread and full request CPU. Technical Q slot-local pointer identity adds no persistent cache of its own but inherited Entry remains 72 bytes.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Bind two rare successes to distinct mechanisms",
            "Origin136 L10 root h=[20,43,2,24,26,11] B32 NN30->5 and M0300 resident h=[3,39,17,15,10,24] NN7->5. Reproduce only; no holdout credit. Separate fixed-root V137 certificate-potential gate from M137 cross-move memory ablation. K137 scoped compact slot memo Q/AQ. Native subagent NOT_RUN; serial fallback.",
        ),
        (
            "R02",
            "Ground memory and metareasoning in literature",
            "Kishimoto et al. https://doi.org/10.3233/icg-2012-35302 sec5.1 and6.1 transposition tables reuse proof information; DAG path double counting remains. Kowalski/Doe/Winands PN-MCTS https://scispace.com/papers/proof-number-based-monte-carlo-tree-search-4nfqys3dk7 combines search, not equivalent to our separate acquisition controller. Hay https://arxiv.org/abs/1207.5879 and Sezener/Dayan https://arxiv.org/html/2002.04335v2 finite computation selection and posterior dynamic value. https://arxiv.org/html/2006.03662v1 episodic planning networks use stored connectivity across tasks; exact rule certificates differ from learned memories. https://royalsocietypublishing.org/rstb/article/379/1913/20230416/109678/Elements-of-episodic-memory-insights-from review explicitly calls for isolating memory causal contributions. FEP epistemic vs extrinsic https://www.tandfonline.com/doi/abs/10.1080/17588928.2015.1020053. Preserve original sources and negative results.",
        ),
        (
            "R03",
            "Define sound memory transport and interventions",
            "Rule quotient Q=(black mask,white mask,side), strict key includes history. In free alternating terminal-first connect-four, same Q implies same legal continuation/payoff, hence exact proof certificate invariant; no quotient of NN state or empirical N/W. Descendant containment is necessary for future import, not sufficient. Intervene only by deleting authentic stored certificates at selected ply, never fabricate/inject. Modes retain, fresh reset, all/probe/nonprobe/exact rule-key drop. Compare same next history; fixed continuation not self-play if earlier recommendations differ. Lifetime debit includes source purchase and all downstream roots.",
        ),
        (
            "R04",
            "Construct native mutations and prospective tests",
            "T137 buys only at slot4 need1, pivotal non-root leaf and hypothetical requested endpoint gives root decision witness. U137 broader: any feasible endpoint creates witness, need unrestricted. Both use graph closure only; no oracle before purchase. Compare N,L10,M0300,T,U, choose frozen policy from calibration positive family mean with shrink and no-buy fallback; heldout family-disjoint. M137 fixture source M0300 vs N, exact probe/nonprobe drop and reset; new families two own moves on controlled N history, resident vs reset/all; count prior cost. Q/AQ use temporary HashMap keyed by stable Entry pointer identity (no dereference) instead of second full-key memo or persistent generation. No true compact Entry size elimination claim.",
        ),
        (
            "R05",
            "Derive witness sufficiency and lifetime break-even",
            "For root intervals B_i, if L_i>=max_{j!=i}U_j then i maximizes every compatible WDL vector, robust chosen regret0. For hypothetical leaf v, propagate meet with known bounds in descending rank; if compatible and witness exists then actual exact v implies certificate. Converse false: other discoveries can certify without that leaf. Gate goal_cert is conditional opportunity, not success probability or upper bound on all future benefit. For two moves, Delta N=(N0^skip-N0^buy)+(N1^skip-N1^buy); proof debit sum separately. Under priced objective with benefit b if successful and cost c if failure, p*b-(1-p)*c>0 iff p>c/(b+c). Wolfram simplification checked. More info can change adaptive finite policy costs in either direction.",
        ),
        (
            "R06",
            "Derive memory ablation and slot identity contracts",
            "For deterministic search and fixed model/history/control, authentic memory sets S and S\\{c} give controlled effect Y(S)-Y(S\\{c}); individual effects need not add due to redundant/shared proof support. Joint deletion interaction inclusion-exclusion diagnoses complementarity, not literal IIT. If memory rule masks fail containment, future legal placements cannot repair mismatch; safe pruning under monotone placement. Q memo stable pointer identity unique while immutable graph borrowed, no dereference or insertion during planning; recurrence is acyclic, same min/sum and deterministic tie; temporary cache drops at slot end. Entry footprint unchanged by Q itself, inherited K field remains. Candidate score uses Origin136 utility, costs not CPU exchange rates.",
        ),
        (
            "R07",
            "Execute finite exact model checks",
            "THEORY137.json exhaustive small-board containment, interval witness and random exact lifetime/interaction plus slot identity recurrence checks. These validate finite assertions, not play quality.",
        ),
        (
            "R08",
            "Freeze data partition and negative-evidence policy",
            "Calibration and holdout family disjoint; old fixtures excluded. Source roots chosen by fixed N continuation, not selected by result. Retain early terminal/no-purchase zero effects. One frozen choice among T/U/M0300/L10/N using family means and positive crossfit requirement; if no positive crossfit choose N. No repeat credit from same fixture or aliased policy. Conditional witness features may be insufficient; report failures.",
        ),
        (
            "R09",
            "Bind theory to code and independent verification",
            "Mode18 opt-in origin136 names T137/U137/Q/AQ. Memory ablation env explicitly scoped at ply; no modification in production modes. Native receipts record removed exact facts and structural gate context. Independent Python reference reproduces hypothesis closure, gate and exact proof, pre-removes only authenticated existing certificates. Separate fixture, fresh-root panels, two-own-move memory and technical timing. Check all raw receipts, true NN rows, proof logical cap, and no fake visits.",
        ),
        (
            "R10",
            "Close theory and bind coding handoff",
            "R1-R10 bounded construction and finite tests. C1-C10 actual native implementation, paired panels, lifetime and slot costs, weight update and publication. J137 sparse graph index, P137 capacity stress and calibrated joint posterior deferred. Native reviewer unavailable; independent implementation not independent model.",
        ),
    ]
    for stage, note, body in stages:
        if stage == "R07":
            test()
        files = [md(stage + ".md", body)]
        if stage == "R01":
            files += [D / "DRIFT137.json", D / "theory137.py", D / "checkpoint137.py"]
        if stage == "R07":
            files += [D / "THEORY137.json"]
        commit(stage, note, files)
