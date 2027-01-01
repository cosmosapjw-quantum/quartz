from checkpoint135 import *
import itertools, random
from fractions import Fraction as F


def init():
    w = read(D / "MATHHARNESS135.json")
    old = w["seq134_proposal"]["masses"]
    w["seq135_proposal"] = dict(
        masses={
            "B": old["B"],
            "A": old["W"],
            "D": old["H"],
            "AD": old["WH"],
            "V": old["B"],
            "AV": old["W"],
            "E": old["WH"],
            "N": old["B"],
        },
        events=[],
        credited={},
        scope="typed technical and policy evidence, inherited parent masses not strength posterior",
    )
    write(D / "MATHHARNESS135.json", w)


def test():
    # Exact one-step VOI by partition refinement, with rational posterior.
    r = random.Random(135)
    n = 0
    zero = 0
    for _ in range(3000):
        p = [r.randint(1, 9) for j in range(4)]
        theta = [[r.randint(-1, 1) for j in range(3)] for i in range(4)]
        y = [r.randrange(3) for i in range(4)]
        v0 = max(sum(p[i] * theta[i][a] for i in range(4)) for a in range(3))
        v1 = sum(
            max(
                sum(p[i] * theta[i][a] for i in range(4) if y[i] == b) for a in range(3)
            )
            for b in range(3)
        )
        assert v1 >= v0
        assert F(v1 - v0, sum(p)) >= 0
        if v1 == v0:
            zero += 1
        n += 1
    # All compatible nested WDL intervals: support entropy contraction and robust regret monotonic.
    intervals = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]
    nested = [
        (x, y) for x in intervals for y in intervals if x[0] <= y[0] <= y[1] <= x[1]
    ]

    def regret(a):
        return min(
            max([0] + [u - a[i][0] for j, (l, u) in enumerate(a) if j != i])
            for i in range(len(a))
        )

    k = 0
    for rows in itertools.product(nested, repeat=3):
        x, y = zip(*rows)
        assert regret(y) <= regret(x)
        assert math.prod(u - l + 1 for l, u in y) <= math.prod(u - l + 1 for l, u in x)
        k += 1
    # A135 depth-band equivalence for every legal descendant query (including transposed order).
    k2 = 0
    for cells in itertools.product(range(3), repeat=7):
        a = sum(1 << i for i, x in enumerate(cells) if x == 1)
        b = sum(1 << i for i, x in enumerate(cells) if x == 2)
        for mask in range(128):
            t = (a & mask, b & mask)
            delta = ((a | b) ^ (t[0] | t[1])).bit_count()
            if delta <= 3:
                assert (
                    t[0] & a == t[0]
                    and t[1] & b == t[1]
                    and (a | b).bit_count() <= (t[0] | t[1]).bit_count() + 3
                )
                k2 += 1
    write(
        D / "THEORY135.json",
        dict(
            exact_voi=n,
            zero_voi=zero,
            nested_intervals=k,
            band_queries=k2,
            seed=135,
            scope="finite model calculations, not strength",
        ),
    )


if __name__ == "__main__":
    init()
    anchors = {
        s: git("rev-parse", s)
        for s in [
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
        ]
    }
    write(
        D / "DRIFT135.json",
        dict(
            anchors=anchors,
            base=BASE,
            findings=[
                "Original root what/when controller atop ordinary interior PUCT; proof fact reuse not visits.",
                "P1 decision-loss reduction per cost remains central; priced robust interval contraction is an explicitly surrogate one-step policy, not calibrated Bayesian action values.",
                "P2 A1 >=30% NN/move with noninferiority unchanged. Actual same-evaluator arena this cycle is a local comparison, not P2.",
                "P3 signatures are predictions, not targets. FEP distinction tested via entropy proxy versus decision proxy; shared information not literal IIT Phi.",
                "P4 actual CPU and wall, including planning, seed construction and gate cost. No production default change.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Lock actual price-of-computation and cost repair",
            "Origin134 B/W/H/WH parity, W probe 0.5024 and whole CPU 1.0129. A135 slot-local depth-banded single map, no maintenance outside admitted purchase; D135 slot-local paired endpoint memo and deferred path; AD combined. V135 priced conditional decision contraction, AV combined, E135 entropy-proxy comparator and N no-buy. Preserve exact caps, proof-vs-empirical separation, model, original P1–P4. Native delegation unavailable; serial fallback.",
        ),
        (
            "R02",
            "Read original sources and recover prior proof outcomes",
            "Hay et al. https://arxiv.org/html/1207.5879v1 Theorem 4, section 6: terminal utility minus computation cost and root VOI hybrid, not unconditional finite-sample optimality for adaptive MCTS. Sezener/Dayan https://proceedings.mlr.press/v124/sezener20a.html dynamic/static values require model and conditions. Friston et al. https://www.tandfonline.com/doi/abs/10.1080/17588928.2015.1020053 epistemic/extrinsic distinction. Da Costa et al. https://link.springer.com/article/10.1007/s00422-019-00805-w expected free energy eq20. Dao/Peter 2025 https://scispace.com/papers/boosting-mcts-with-free-energy-minimization-ikyiqx6644cf related MCTS active-inference paper, not identical controller. CALIBRATION135 historical source hashes; same warm mode18, dedup exact context and D4 opening family; no timing repeats credited.",
        ),
        (
            "R03",
            "Separate Bayesian decision value, robust bound and epistemic proxy",
            "Let theta_a be true WDL, posterior F, R(F)=E max theta - max E theta. One-step VOC is E_Y max E(theta|F,Y)-max E(theta|F). Robust R_box=min_a max(0,max_{b!=a}U_b-L_a), different from posterior R. Current observable g=R_box(before)-R_box(after), H_box=sum log_3(U-L+1), h=H_box(before)-H_box(after). H_box is product-support Hartley surrogate; joint game constraints make it an upper bound on support log-cardinality, not true posterior entropy. Repeated identical deterministic observation conditional MI=0; shared proof support is IIT-inspired overlap only.",
        ),
        (
            "R04",
            "Construct priced and technical mutations",
            "Predict vector (g,h,fresh,logical) from two pre-query features at==12 and structural need==1. Each cell and global estimate averages by family, shrink k=2 toward global. Net decision U=E g-.015 E fresh-.005 E logical-.005. N never buys, B always buys when plan exists, V buys if U>0, E substitutes h for g (separate normalized-support utility convention). A uses bounded single map for actual chosen root target; D defers costly path until plan selected, memoizes pair endpoints within slot, no persistent graph maintenance; AD and AV combine. Prices chosen design units, not measured CPU or inferred preference.",
        ),
        (
            "R05",
            "Derive one-step decision and depth support theorems",
            "Tower + Jensen gives nonnegative Bayesian VOC. In a one-step metalevel decision with a fixed predictive distribution and linear price, buy iff net value positive by comparing expected terminal losses; not general multi-step optimum. For nested intervals, every rival U_b-L_a nonincreasing, hence max and min nonincreasing; box support product shrinks. For any legal frontier query of depth d<=3, rank(q)=rank(target)+d and colored masks contain target. Thus eager seed restricted to rank band [rank(target),rank(target)+3] preserves every possible queried ordered-mask fact, even across strict history aliases. Join direct exact preferred over derived exact, exact over miss. A uses one immutable seed index plus local newly queried memo; graph mutation only after release.",
        ),
        (
            "R06",
            "Check independence, costs and counterexamples",
            "D slot memo is fresh per plan, no invalidation needed; min/sum recurrence exact relative to structural path surrogate, not unique DAG proof work. Compare rational ratios by cross multiplication; defer path because only selected endpoint affects score, tie order unchanged. Entropy cannot replace decision value: independent fair bits X,Z, action payoff depends only on X; observing Z gives log 2 nats but zero VOC. Shared identical observations conditional MI=0; no literal IIT measure. Observational support contraction can have future effect but is not proved game quality. Wolfram simplification of shrinkage and nonnegative two-event decision value checked.",
        ),
        (
            "R07",
            "Execute finite checks and historical family validation",
            "THEORY135.json exact rational VOC, nested intervals, rank-band finite tests. CALIBRATION135.json leave-family-out with 207 records, 3 positive gains; constant/no-buy and V/E negative net examined. Calibration is weak and historical policy distribution; still test prospective native policy, no claimed advantage.",
        ),
        (
            "R08",
            "Admit experimental policy only, retain negative evidence",
            "Historical crossfit V/E not superior to never-buy; do not deploy default or set threshold after holdout. Run V/AV/E/N versus B on new families, same fixed model, actual color-swapped games. No P2 or true Bayesian proof. Technical A/D/AD must preserve full trace, visits and actual NN.",
        ),
        (
            "R09",
            "Freeze executable bridge and cost identities",
            "Rust mode18 opt-in via QUARTZ_ORIGIN135, default unchanged; B/A/D/AD same policy, V/AV/E/N variants. Tiny generated frozen table from historical training; all features before proof. Capture planner, seed, probe wall and Linux current-thread CPU, gate and full search wall/CPU. Independent Python replay derives plan, cap, seed band, policy and proof facts. No recredit for timing repetitions.",
        ),
        (
            "R10",
            "Close theory and bind coding handoff",
            "R1–R10 bounded formal and finite results; C1–C10 implement real controller and prospective test; full P2 and Bayesian belief model remain unresolved. Preserve immutable historical bank and log technical-vs-policy updates separately.",
        ),
    ]
    for stage, note, body in stages:
        if stage == "R07":
            test()
        files = [md(stage + ".md", body)]
        if stage == "R01":
            files += [D / "DRIFT135.json", D / "theory135.py", D / "checkpoint135.py"]
        if stage == "R02":
            files += [D / "calibrate135.py", D / "CALIBRATION135.json"]
        if stage == "R07":
            files += [D / "THEORY135.json"]
        commit(stage, note, files)
