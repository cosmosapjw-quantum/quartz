from checkpoint136 import *
import itertools, random, statistics
from fractions import Fraction as F


def init():
    w = read(D / "MATHHARNESS136.json")
    o = w["seq135_proposal"]["masses"]
    w["seq136_proposal"] = dict(
        masses={
            "F00": o["N"],
            "F10": o["V"],
            "F01": o["V"],
            "F11": o["B"],
            "R10": o["V"],
            "R01": o["V"],
            "L10": o["E"],
            "L01": o["E"],
            "M": o["V"],
            "K": o["D"],
            "AK": o["AD"],
            "B": o["B"],
        },
        events=[],
        credited={},
        scope="horizon causal proposal and technical cost; not posterior strength",
    )
    write(D / "MATHHARNESS136.json", w)


def tests():
    # Exact finite Bellman horizon and counterexample to immediate gain as necessary condition.
    # Two independent binary facts, utility 1 if both known; else 0. Buying just one
    # gives immediate utility 0 but with the other observation later yields 1.
    def v(known):
        return int(known == 3)

    assert v(1) - v(0) == 0 and v(3) - v(2) == 1
    # A deterministic probe can change stopping time and future search. Value of
    # same root move is unchanged under deterministic fixed continuation, not minimax.
    r = random.Random(136)
    n = 0
    neg = 0
    covchecks = 0
    for _ in range(4000):
        y = [F(r.randint(-16, 16), 8) for i in range(4)]
        d0 = y[1] - y[0]
        d1 = y[3] - y[2]
        s = y[3] - y[2] - y[1] + y[0]
        assert d1 - d0 == s and y[3] - y[0] == d0 + (y[2] - y[0]) + s
        neg += s < 0
        n += 1
        a = [F(r.randint(-8, 8), 8) for i in range(6)]
        b = [F(r.randint(-8, 8), 8) for i in range(6)]
        ma = sum(a) / 6
        mb = sum(b) / 6
        va = sum((x - ma) ** 2 for x in a) / 6
        vb = sum((x - mb) ** 2 for x in b) / 6
        c = sum((x - ma) * (z - mb) for x, z in zip(a, b)) / 6
        vd = sum(((x - z) - (ma - mb)) ** 2 for x, z in zip(a, b)) / 6
        assert vd == va + vb - 2 * c
        if c >= 0:
            assert vd <= va + vb
        covchecks += 1
    # Finite cap accounting: two 8 slots or one 16, never more than 16.
    cfgs = [(0, 0), (8, 0), (0, 8), (8, 8), (16, 0), (0, 16)]
    capchecks = 0
    for x, y in cfgs:
        for f in range(x + 1):
            for g in range(y + 1):
                assert f + g <= 16
                capchecks += 1
    # Entry-resident generation cache vs independent fresh recursion in DAG.
    checks = 0
    for _ in range(250):
        N = 14
        ch = [[] for i in range(N)]
        bs = [(-1, 1)] * N
        memo = {}
        epoch = 0

        def calc(k, g, cached):
            i = int(g == 1)
            a = memo.get(k)
            if cached and a and a[0] == epoch and a[1][i] is not None:
                return a[1][i]
            l, u = bs[k]
            v = (
                1000000
                if not l <= g <= u
                else 0
                if l == u
                else 1
                if not ch[k]
                else min(calc(x, -g, cached) for x in ch[k])
                if g == 1
                else min(1000000, sum(calc(x, -g, cached) for x in ch[k]))
            )
            if cached:
                a = memo.get(k)
                vls = a[1].copy() if a and a[0] == epoch else [None, None]
                vls[i] = v
                memo[k] = (epoch, vls)
            return v

        for j in range(20):
            k = r.randrange(N)
            if k < N - 1 and not ch[k]:
                ch[k] = r.sample(list(range(k + 1, N)), r.randint(1, min(N - k - 1, 3)))
            else:
                bs[k] = r.choice([(-1, 0), (0, 1), (-1, -1), (0, 0), (1, 1)])
            epoch += 1
            for i in range(N):
                for g in (-1, 1):
                    assert calc(i, g, True) == calc(i, g, False)
                    checks += 1
    write(
        D / "THEORY136.json",
        dict(
            factorial_exact=n,
            negative_interaction=neg,
            paired_variance=covchecks,
            cap_cases=capchecks,
            epoch_dag_checks=checks,
            seed=136,
            scope="finite exact surrogate calculations, not minimax or strength",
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
            "3bcaa435:docs/legacy/mcts_study/v2.0/quantum-theory-foundations-v2.md",
            "7241ad0c:docs/THESIS.md",
        ]
    }
    prev = ROOT / "docs/research/quartz_origin135_priced_metacontrol_20261203"
    write(
        D / "DRIFT136.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior_evidence={
                x: sha(prev / x)
                for x in (
                    "REPORT135.json",
                    "CALIBRATION135.json",
                    "AUDIT135.json",
                    "NEXT135.md",
                    "MATHHARNESS135.json",
                )
            },
            findings=[
                "Original independent what/when metacontrol and plain interior PUCT retained; computation interventions affect actual proof sidecar not fake empirical visits.",
                "P1 requires future terminal decision-loss per cost, not immediate interval contraction. New causal outcomes are finite-policy effects, not calibrated minimax posterior.",
                "P2 original A1 >=30% NN/move and noninferiority target unchanged; same X1 diagnostic cannot replace original benchmark.",
                "P3 GM signatures remain predictions, not fit targets; conditional interaction inspired by integrated information but not IIT Phi. FEP instrumental/epistemic distinction measured on horizon and support separately.",
                "P4 include actual proof, NN and thread/process CPU. K entry-resident cache changes Entry size; measure overhead and do not promote default.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Freeze finite-horizon intervention question",
            "Origin135 207 purchases/32 families, only 3 immediate gains, V 9 versus152 fresh queries but identical NN and N no-buy. Origin136 tests whether fixed-root computation changes terminal decision, NN debit or actual finite-policy rollout. F00/F10/F01/F11 factorial two slots 4/12, R10/R01 concentrated16, L10/L01 graph-directed leaf8; K/AK entry-resident slot generation technical mutations. Learned M one-slot policy from new family-separated paired data. No default promotion, no native subagent (NOT_RUN).",
        ),
        (
            "R02",
            "Reconcile causal horizon with primary literature",
            "Sezener & Dayan 2020 https://arxiv.org/html/2002.04335v2 Def1 dynamic value integrates future resolved leaves under posterior and idealized sampler assumptions; this experiment instead compares finite realized continuations. Hay et al. https://arxiv.org/abs/1207.5879 metalevel cost and reward at termination; exact dynamic policy generally expensive. Variance Reduction in Monte-Carlo Tree Search https://proceedings.neurips.cc/paper_files/paper/2011/file/d736bb10d83a904aefc1d6ce93dc54b8-Paper.pdf sec3.2 common random numbers reduces variance only for positive covariance. Friston https://www.tandfonline.com/doi/abs/10.1080/17588928.2015.1020053 epistemic/extrinsic distinction. Gao https://arxiv.org/abs/2102.04907 shared proof work not additive. Prior CALIBRATION135 and AUDIT135 hash-bound, not recredited as new data.",
        ),
        (
            "R03",
            "Define intervention and realized horizon objective",
            "Let s_t be strict graph, empirical N/W, evaluator state, exact memory and root. Same frozen X1 and deterministic serial restart from same game history with fresh memory; verify pre-slot prefix steps and proof receipt context. For fixed continuation pi and budget B define outcomes N_z, R_z (chosen robust regret bound), W_z (actual fixed-policy terminal WDL), C_z proof physical/logical. Y_z=.5 W_z-.25 R_z-.25 N_z/(B+1)-.02 paid_z/16-.01 logical_z/16. Prices are dimensionless declared exploration objective, not CPU or Bayes utility. Keep all components separate. Difference Y_buy-Y_skip is realized controlled finite-policy value, not posterior optimal value. Terminal game continuation uses common deterministic no-buy policy with fresh root memory; identical recommendation gives identical continuation by construction.",
        ),
        (
            "R04",
            "Construct bounded mutation and family split",
            "F00 no purchase but shadow plan for matched intervention; F10/F01 single8 at4/12; F11 both8; R10/R01 single16 at4/12; L10/L01 single graph-directed leaf8 with Origin133 pivotal reverse cone. F00 is diagnostic plan-matched, production N bypass planner. Train on 24 D4 families and hold out 16, no test use in fit. Two starting states per family where nonterminal (initial4 and N-generated later state); assign B32/64 by fixed seed; separate technical six families B16/32/64. M chooses one slot globally using training estimates and a four-cell action string 0 skip/1 root8/2 root16/3 leaf8; require >0 estimated net, shrink family cell mean to zero and minimum four families. Frozen model before holdout; compare M vs N/B/V135 and paired effects. K/AK reuse D135 endpoint memo with entry-local epoch, no persistent validity maintenance.",
        ),
        (
            "R05",
            "Derive causal and nonadditive horizon identities",
            "For deterministic engine E and frozen state x, F10 and F00 identical until slot4; F01 and F00 until slot12; F11 and F10 until slot12 conditional on reaching; induction on equal observations and transitions. Thus paired difference at fixed cap isolates admission intervention, including possible downstream selection/stop. Intention-to-treat retains early-stop zeros. Factorial S=Y11-Y10-Y01+Y00=(Y11-Y10)-(Y01-Y00). It quantifies policy interaction across slots including changed eligibility, not pure statistical mutual information or literal IIT. If immediate proof creates no change in root regret yet affects downstream exploration/stop, horizon effect may be nonzero; two-fact AND example. Fixed same recommendation and continuation means WDL exactly same, but differing search costs may matter. CRN Var(Y1-Y0)=Var(Y1)+Var(Y0)-2Cov; conditional family averaging prevents pseudo-replication. A signed realized effect need not be positive even under ideal Bayesian VOC nonnegativity.",
        ),
        (
            "R06",
            "Derive generation cache and scope of proof caps",
            "Ranked acyclic graph implies n(k,g) recurrence unique. Store both endpoint values in Entry with per-plan epoch; lookup iff epoch and endpoint valid. Each slot starts fresh epoch, no inter-slot stale values; no topology mutation during planner. Induct decreasing rank for parity with fresh map; preserve tie order by same cross multiplication/min. K entry-local pair avoids second HashMap but increases Entry footprint; exact parity and actual CPU measurement required. F11 logical cap8+8; R variants16+0; M single slot cap<=16 by validation. L branch may pivot only for positive compatible width gain, no hypothetical write. Distinguish robust chosen regret and min box regret; proof info can change chosen action without improving true WDL. Wolfram verified paired variance sign algebra and objective difference.",
        ),
        (
            "R07",
            "Execute exact finite model and dependency checks",
            "THEORY136.json: factorial identities, paired variance, bounded debit and synthetic epoch DAG recurrence checked. No inferred game effect from synthetic cases.",
        ),
        (
            "R08",
            "Freeze claims and no-buy control",
            "Admit causal data generation even if all candidates negative. Split training and holdout by D4 family. Train M only after calibration receipts locked. Report actual WDL under common finite continuation, not minimax, separate exact certificate/NN and costs. All-zero model may alias N; still execute native held-out policy and compare, no extra credit for alias. FEP epistemic support contraction vs actual horizon utility measured separately; IIT-inspired factorial interaction only.",
        ),
        (
            "R09",
            "Map math to executable Rust and Python",
            "Use existing proof130 run130 and purchase133, opt-in epoch136 variant; keep original mode18 and 135 policy unchanged. Record planned action and skip in diagnostic F00; cap/depth/pivot receipts and strict prefix parity. Native M configuration string validated single nonzero slot. K/AK generation cache in Entry and plan135 path, same semantics. Python reference independently replays proof and conditional gate. Run new family panels, continuation WDL using N policy, matched B16/32/64 technical timing and native arena only if feasible; do not credit forced rollout as strength.",
        ),
        (
            "R10",
            "Close theory and bind execution",
            "R1–R10 finite-horizon model and test plan complete. C1–C10 native experiments, calibration/holdout and cost typed evidence; unresolved true posterior, independent evaluator and original P2; J sparse index and P capacity held as alternative candidates.",
        ),
    ]
    for stage, note, body in stages:
        if stage == "R07":
            tests()
        files = [md(stage + ".md", body)]
        if stage == "R01":
            files += [D / "DRIFT136.json", D / "theory136.py", D / "checkpoint136.py"]
        if stage == "R07":
            files += [D / "THEORY136.json"]
        commit(stage, note, files)
