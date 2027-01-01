from checkpoint122 import *
from collections import Counter

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin121-calibration-20261202",
    ).split()[0]
    == BASE
)
s = read(P121 / "SOURCE121.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    original_blobs={},
    inputs={},
    books=read(D / "BOOKS122.json"),
)
for p, h in s["original_blobs"].items():
    got = hashlib.sha256(
        subprocess.check_output(["git", "show", p], cwd=ROOT)
    ).hexdigest()
    assert got == h
    src["original_blobs"][p] = got
for f in [
    P121 / "REPORT121.json",
    P121 / "AUDIT121.json",
    P121 / "MATHHARNESS121.json",
    P121 / "PLAN121.json",
    P121 / "DIAGNOSTICS121.json",
    P121 / "MODEL121.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN121 / "mcts_demo121",
    P110 / "MATHHARNESS110.json",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE122.json", src)
w = read(P121 / "MATHHARNESS121.json")
p = w["seq121_proposal"]["masses"]
w["seq122_proposal"] = dict(
    masses={
        "X": p["X"],
        "T": p["T"],
        "S": 4.003,
        "L": p["A"],
        "R": p["T"],
        "V": p["T"],
        "F": p["T"],
        "D": p["T"],
        "E": p["C"],
        "G": p["C"],
    },
    evidence_ids=[],
    scope="inherited proposal priors, S previous Origin119 mass, L and short proof proposals initialized from nearest parents, no repeated historical credit",
)
write(D / "MATHHARNESS122.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Freeze Origin121 and uploaded book identities",
    """Origin121 calibration improved rare event prediction but C lost strongest X/T on independent utility. Low cache hit rejected. Target direct computation treatment utility at common resident 16-visit prefix, separate development and test D4 root groups. Full alternative macro panel S,L,R,V,F,D,X,T; learned E/G. Preserve B5 and exact readout, prior P2. Native agents NOT_RUN, serial fallback. No new evaluator training or full game minimax claim.""",
    [
        D / "SOURCE122.json",
        D / "BOOKS122.json",
        D / "checkpoint122.py",
        D / "theory122.py",
    ],
)
st(
    2,
    "Use Wager and Polyanskiy-Wu as essential mathematical sources",
    """Read supplied Wager draft §§1.1,2.2,3.1,5.1-5.2,14.1: potential outcomes precede estimation, overlap cannot be manufactured from deterministic logs, policy value independent test, sequential state and treatment dependence. Actual simulator permits all defined potential outcomes for a finite root and frozen tail, so no inverse-propensity correction required for primary panel. Known-propensity IPW and AIPW equations 5.4/5.7 tested with synthetic randomized masking of actual panel for future cheaper logging (not substitute for actual interventions). Polyanskiy-Wu prepublication Proposition4.7 and Theorems2.15,2.17,3.2: Gibbs law over finite policies, KL and mutual-information diagnostics; §28.3 Bayes risk for decision loss. Explicit book page anchors and hashes BOOKS122.json. Additional primary literature Tolpin/Shimony MCTS Based on Simple Regret 2012 (https://cdn.aaai.org/ojs/18221/18221-77-21737-1-2-20210717.pdf), Kaufmann/Koolen NeurIPS2017 (https://proceedings.neurips.cc/paper_files/paper/2017/hash/a6d259bfbfa2062843ef543e21d7ec8e-Abstract.html), Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html: distinguish final decision from rollouts, account for non-immediate computations; do not import iid leaf or optimality hypotheses. Zhou/Athey/Wager doi:10.1287/opre.2022.2271 multi-action restricted policy class. Exa, SciSpace, Parallel excerpts and web official abstract checked. Web PDF screenshot attempt failed; use abstract/text, no figures relied on.""",
)
st(
    3,
    "Define paired potential utilities and pre-treatment state",
    """Unit is ordered board with frozen evaluator, rule, 16-visit resident prefix and empty local proof frontier, two fixed tail opponents averaged. S=STOP, L=continue resident NN/MCTS up to32 visits (actual paid rows), R=8 child+ goal queries on unresolved visible incumbent, V=8 child- goal on first unresolved rival, F=R then 8 same goal on same retained frontier if feasible, D=R then 8 verify original rival if no root win and rival available, X/T exact old fixed policies. Invalid target falls back to STOP within named deterministic macro; no hidden oracle. U_i(a)=mean(Y-tail own NN/128)-root NN/128-proof logical queries/4096. Pairs share tail for same chosen move and same opponent, no double independent sample. Distortion d_i(a)=max_c U_i(c)-U_i(a) only relative to measured macro class; not game-theoretic simple regret. Different macro requests replay identical prefix, not physical MCTS cloning; verify exact prefix and shared R8 work/slices. Early solved states common treatment effect zero. Two-stage D/F are fixed recipes not optimal dynamic policies.""",
)
st(
    4,
    "Construct empirical welfare and Gibbs policy mutations",
    """Candidate deterministic rules: 8 constants plus 2 fixed stumps (occupancy<=8; visit gap<=2 after16, each side any of8 actions, excluding equal pairs); class size120. One fixed training panel48 roots, independent test24, arena16, transfer8. No test tuning. E picks empirical best policy with deterministic first tie. G computes Gibbs distribution over rules with prior weights from existing MathHarness (half total constants, half stumps, side weights product normalized) and temperature tau=.05 in utility units; deploy marginal action distribution using a fixed predeclared board hash pseudo-uniform, not IID random seed claim. Exact full-panel G expected utility separate from realized hash policy. Compute oracle per-state upper envelope and empirical distortion, policy class gain, mutual information of 4-bin state and empirical oracle action, not proof that information implies gain. F/D test nonmyopic fixed action complementarity, not Bellman optimum.""",
)
st(
    5,
    "Derive paired policy regret, known-propensity DR and Gibbs identity",
    """For finite panel all U_i(a) observed, Vhat(pi)=n^-1 sum U_i(pi(z_i)); compare to S/T/X directly, no unconfoundedness needed beyond consistent isolated treatment versions. Wager (5.17)-(5.19): V(pi*)-V(pihat)=(V-Vhat)(pi*)+[Vhat(pi*)-Vhat(pihat)]+(Vhat-V)(pihat)<=2 sup|Vhat-V|; no population bound asserted without sampling assumptions. For randomized logging e(a|z)>0, DR score m_a(z)+1{W=a}(U(W)-m_a(z))/e(a|z); conditional expectation equals U(a) for fixed full panel and known propensity. Evaluate actual policy fixed before new outcomes, replay random masking; no fictitious e for deterministic historical A/C. For rule prior q>0 and score v_pi=Vhat(pi), p*=q exp(v/tau)/Z, by direct expansion of KL, tau log Z - [E_p v-tau D(p||q)]=tau D(p||p*). Gibbs maximal regularized empirical objective; unregularized EWM has >= training mean than mixture. For finite fixed rules prior, Gibbs expected empirical loss <= tau log(1/q(pi_best)) relative to EWM. Not a PAC-Bayes population guarantee. Data processing: bin compression cannot increase MI with oracle action; risk loss = empirical regret from restricting policy, measured directly. XOR witness shows two observations jointly informative even when singly uninformative, motivation for F/D; not IIT Phi. FEP operational expected paid decision risk, no biological claim. Gibbs weights connect statistical physics to causal welfare, not physical temperature.""",
    [D / "math122.py"],
)
st(
    6,
    "Audit identifiability and cost accounting",
    """Actual prefix identical ordered backups and NN rows for all fixed recipes; L may use extra rows, compare prefix only. No post-treatment features in E/G; pre bin from legal count and viable visit gap. Mask invalid incumbent/rival via defined STOP; no unlogged computation. R/F/D first R8 identical, verify second slice before equals first paid for F, D uses rival tree; branch exact signs child/root negation. Scope finite panel and two fixed opponents, no IID slice inference. Bootstrap stratifies roots, not tail/arm repeats. Cross-fitting grouping D4 root; training and test panels disjoint from available old starts and trajectories, not guarantee no downstream convergence.""",
)
subprocess.run(
    [sys.executable, str(D / "math122.py")],
    check=True,
    stdout=(D / "THEORY_CHECK122.json").open("w"),
)
st(
    7,
    "Execute finite arithmetic and Gibbs checks",
    """Exact finite multi-action IPW/AIPW identities with arbitrary misspecified means, exact EWM regret inequality; stable Gibbs KL identity numerically checked, explicit XOR witness. Wolfram checked known propensity identity. Retained proof correctness inherited and will replay new macros independently. No inference of proof success from latent probability.""",
    [D / "THEORY_CHECK122.json"],
)
ct = Counter()
for split in ("CAUSALDEV", "CAUSALTEST"):
    for l in (RUN121 / (split + "121.jsonl")).open():
        r = json.loads(l)
        ct["roots"] += 1
        ct["T_X_changed"] += r["arms"]["T"]["best"] != r["arms"]["X"]["best"]
        ct["C_T_changed"] += r["arms"]["C"]["best"] != r["arms"]["T"]["best"]
        ct["C_T_queries_delta"] += sum(
            p["work"]["queries"]
            for p in (
                (
                    ((r["arms"]["C"].get("meta") or {}).get("reinvest114") or {}).get(
                        "decision117"
                    )
                )
                or {}
            ).get("proofs", [])
        ) - sum(
            p["work"]["queries"]
            for p in (
                (
                    ((r["arms"]["T"].get("meta") or {}).get("reinvest114") or {}).get(
                        "decision117"
                    )
                )
                or {}
            ).get("proofs", [])
        )
write(
    D / "HISTORICAL122.json",
    dict(
        counts=dict(ct),
        sources={
            str(RUN121 / (s + "121.jsonl")): sha(RUN121 / (s + "121.jsonl"))
            for s in ("CAUSALDEV", "CAUSALTEST")
        },
        scope="historical macro disagreement and cost, not new causal labels or credit",
    ),
)
st(
    8,
    "Quantify actual prior policy disagreement and target new counterfactuals",
    """Historical X/T/C often same final move despite different work; only disagreements can change continuation Y; same move contrast is pure root cost. Do not fit to prior selected-slice certificate outcomes. New full actual treatment panel with short proof and NN alternatives; failure of sparse cache does not imply no cross-root reuse.""",
    [D / "HISTORICAL122.json"],
)
st(
    9,
    "Translate book-derived theory to native treatment and learning contract",
    """New opt-in bit31 with subcode16-23, S/L/R/V/F/D/E/G. E/G consume generated immutable table after training, actual runtime calls only selected macro (not oracle alternatives). Code uses existing X/T branches unchanged, same MCTS prefix. Reference exact work and trace replay for R/F/D/V. EWM+Gibbs plus complete label policy evaluation; actual two opponents. Native RED/GREEN and independent comparison to all fixed actions, arena/transfer. Fit before new holdout; no auto Origin123.""",
)
st(
    10,
    "Close scoped theory with executable handoff",
    """Theoretical research R1-R10 complete; proof of finite identities, source-specific books and actual prior evidence preserved. Coding C1-C10 to implement action macros, train causal full-panel policies, freeze binary/table before test, actual native policy selection and games, costs and audits, publish each stage. No new strong evaluator training; serial fallback.""",
)
