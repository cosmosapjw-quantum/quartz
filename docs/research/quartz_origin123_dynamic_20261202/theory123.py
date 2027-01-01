from checkpoint123 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin122-intervention-20261202",
    ).split()[0]
    == BASE
)
s = read(P122 / "SOURCE122.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    original_blobs={},
    inputs={},
)
for p, h in s["original_blobs"].items():
    got = hashlib.sha256(
        subprocess.check_output(["git", "show", p], cwd=ROOT)
    ).hexdigest()
    assert got == h
    src["original_blobs"][p] = got
for f in [
    P122 / x
    for x in (
        "REPORT122.json",
        "AUDIT122.json",
        "DIAGNOSTICS122.json",
        "MATHHARNESS122.json",
        "MODEL122.json",
        "PLAN122.json",
        "BOOKS122.json",
    )
] + [
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN122 / "mcts_demo122",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
books = read(P122 / "BOOKS122.json")
books["causal"]["new_readings"] = [
    "PDF 191-194 printed190-193: 14.6, Prop14.1, treatment-confounder feedback example",
    "PDF 200-202 printed199-201: (14.21)-(14.25) sequential AIPW and martingale terms",
    "PDF 206-208 printed205-207: Def15.1, (15.1)-(15.4), horizon curse and Markov structure",
]
books["information"]["new_readings"] = [
    "PDF 509-511 printed484-486: Def24.2, Theorem24.3, Theorem24.4, nonasymptotic converse",
    "PDF 512-513 printed487-488: Def24.5, Theorem24.8, iid hypothesis for single-letterization",
]
books["new_provenance"] = (
    "Exact prior attached files reopened in current chat. Inherited byte hashes from verified Origin122 BOOKS; no redistribution. New chapter references checked against actual pages, not claimed entire books read."
)
write(D / "BOOKS123.json", books)
src["books"] = books
write(D / "SOURCE123.json", src)
w = read(P122 / "MATHHARNESS122.json")
m = w["seq122_proposal"]["masses"]
w["seq123_proposal"] = dict(
    masses={
        **{a: m[a] for a in "SRVFDXT"},
        "U": m["F"],
        "J": m["D"],
        "P": m["D"],
        "Q": m["V"],
        "B": m["E"],
        "H": m["E"],
    },
    evidence_ids=[],
    scope="inherited nearest-parent proposal masses, not independent evidence; no new weight credit from repeated old data",
)
write(D / "MATHHARNESS123.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Freeze parent and baseline continuation target",
    """Origin122 E/G lost actual arena despite positive random-root E. Reuse scoped P2 frozen and original three Git blobs. New target: one-deviation advantage under fixed own T continuation and fixed opponent T or X, inclusive own NN AND proof costs, not previous B5/A1 tail. Sample real reached black-to-move states from newly generated T vs X games, one state per opening family; train48, test24 independent, arena16, transfer8. Native subagents unavailable, serial fallback. Keep original PUCT and exact certificates, no new evaluator training, no broad NI.""",
    [
        D / "SOURCE123.json",
        D / "BOOKS123.json",
        D / "checkpoint123.py",
        D / "theory123.py",
    ],
)
st(
    2,
    "Apply dynamic causal inference and rate-distortion original texts",
    """Wager draft Ch14 (14.6)-(14.7) and 14.21-14.25, Ch15 Def15.1 and 15.1-15.4: sequential intervention changes distribution of subsequent states; known logging probabilities and honest value predictions permit sequential DR. Do not infer sequential ignorability from deterministic historical actions; full replay panel identifies scoped potential outcomes. Ch15 long-horizon mixing assumptions not imported into finite absorbing game. Polyanskiy-Wu Def24.2, Thm24.3/24.4, Def24.5 and Thm24.8: finite distortion criterion and DPI converse, no iid block claim for MCTS states. Use actual counterfactual utility as distortion; compute finite empirical information relaxation not operational coding rate. Primary sources: Kakade/Langford ICML2002 policy advantage under target occupancy (https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf; extracted equation only), Sezener/Dayan UAI2020 (https://proceedings.mlr.press/v124/sezener20a.html) static/dynamic VOC, Laroche et al ICML2019 (https://proceedings.mlr.press/v97/laroche19a.html) baseline bootstrapping, Jiang/Li ICML2016 (https://proceedings.mlr.press/v48/jiang16.html) sequential DR, Ortega et al arXiv:1512.06789 bounded rationality. Official abstracts/excerpts and connector discovery checked; independently derive finite result, do not claim SPIBB guarantee or their asymptotic assumptions. Book page records in BOOKS123.json.""",
)
st(
    3,
    "Define finite horizon baseline advantage and resident second state",
    """At an own-turn state x (full board, evaluator/procedure identity, opponent fixed, history as necessary), U_o(x,c)=terminal signed Y - own NN/128 - own logical proof queries/4096, root macro c then T continuation. Opponent o in {T,X}; utility averages both; exact scoped advantage A_o^T=U_o(x,c)-U_o(x,T). Include all tail own proof queries and NN, terminal reward once. Within turn common 16 resident MCTS visits, first R or V 8-query proof and actual retained tree; post-slice state includes original candidate identity, root bounds, remaining obligation, query count. Feasible second actions STOP/resume same goal/switch original other branch. Fixed no-op fallback when infeasible; exact win ends. Opponent policy and estimator fixed. No minimax guarantee.""",
)
st(
    4,
    "Mutate fixed proof recipes into learned second decisions",
    """S,R,V,F,D,X,T preserved; U=V then resume original V goal, J=V then investigate original incumbent, with exact feasibility. P=R first + learned second action, Q=V first + learned second action. Fit second decision on first24 training families only: bin 0 unresolved nonresumable or need>8, 1 unresolved feasible need<=8, 2 exact loss,3 exact draw,4 exact win. Choose among STOP,resume,switch by mean paired net gain vs STOP, only supported n>=4 and gain>0; mask at runtime, no second-action forced if exact win. Fit first decision B/H on remaining24 families: four pre-treatment bins from visit gap>2 and presence of exact arm; actions T,S,P,Q. B switches from T if best paired mean>0 and n>=4; H if mean>standard error and n>=6. Baseline fallback T; all are exploratory not safety guarantees. Split by family before outcomes, no E/G or paid NN extension promotion. Full fixed panel on all states; heldout actual dynamic aliases checked against selected paths.""",
)
st(
    5,
    "Derive finite performance difference and decision-aware information distortion",
    """For fixed opponent o, finite horizon with absorbing states, define V^T(x)=E_T sum remaining rewards, reward includes per-turn cost and terminal Y. A^T(x,c)=E[r+V^T(x')|x,c]-V^T(x). For any pi, tower and telescoping imply J(pi)-J(T)=E_pi sum_{own turns} A^T(x,c), since V^T(absorbing)=0. Pointwise nonnegative advantages over target reachable states suffice for improvement; positive mean on baseline occupancy does not. Example baseline stays at s0 then gets1; target moves to s1 with same baseline continuation1, then chooses reward0; unvisited s1 negative advantage. For resident two-step first i, poststate z_i, fixed option values U(i,j) with paid costs included: choose second j(z_i)=argmax E[U(i,j)|z_i]; no expectation over unknown transitions at deployment. First chooses max conditional value of frozen second policy against T; independent data avoid same-root maximization bias. For representation f, empirical D(f)=E[max_c U]-E[max_c E(U|f(X))]; nested refinement reduces D by Jensen/max inequality. For any stochastic computation-label channel p(c|i), d(i,c)=max U_i-U_i(c), finite information relaxation min I+beta E d. Given q, optimal p ∝ q exp(-beta d); minimizing over q yields marginal, convex f(q)=-E log Σ q exp(-beta d); derivative g_a=-E exp/Z, lower bound f(q)+min g+1. Use actual full panel, report numerical KKT gap and finite target, not iid coding theorem or accessible oracle. Gibbs statistical-mechanics interpretation with beta in inverse utility. Sequential DR for known logging p1,p2: m0+I1/p1(m1-m0)+I1I2/(p1p2)(Y-m1) has conditional expectation Y of fixed path. Distinct cost of info and utility, no literal physical FEP or IIT Phi; second-stage work/certificate channels test decision-relevant information integration.""",
    [D / "math123.py"],
)
st(
    6,
    "Check scope, sign, degeneracies, and failure modes",
    """Finite horizon max49 stones, proof bounded depth3 and 16 queries for short macros, root NN<=17. Original child +1 means root -1. Resumable iff interval unresolved and 0<work(goal)<INF. Switch only original other visible unknown and no first +1 root certificate. STOP cost0 after prefix or slice, no post-treatment variable in first decision. Full information panel no propensity correction needed; hypothetical two-step DR verifies logger identity only. Actual T/X receipt trajectory source and selected root baseline-X tail parity check, no downstream convergent state exclusion claim. H lower SE threshold heuristic, not SPI proof. Compression diagnostics use same finite sample, best in-sample not prospective.""",
)
with (D / "THEORY_CHECK123.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math123.py")], check=True, stdout=o)
st(
    7,
    "Run finite exact identities and constructive counterexample",
    """Executed exact finite performance difference, sequential DR and nested partition tests, plus explicit occupancy counterexample. Wolfram symbolic DR identity returned True. No independent native agent available. Next code will implement actual retained frontiers and verify against reference Obligation.""",
    [D / "THEORY_CHECK123.json"],
)
prev = read(P122 / "DIAGNOSTICS122.json")
ct = {}
for f in sorted((RUN122 / "arena").glob("*.jsonl")):
    counts = {}
    for l in f.open():
        g = json.loads(l)
        for z in g["moves"]:
            if z["side"] != "X":
                continue
            d = ((z.get("meta") or {}).get("reinvest114") or {}).get("decision117")
            k = (
                "early"
                if not d or d.get("choice122") is None
                else "SLRVFDXT"[d["choice122"]]
            )
            counts[k] = counts.get(k, 0) + 1
    ct[f.name] = dict(counts=counts, sha=sha(f))
write(
    D / "HISTORICAL123.json",
    dict(
        arena=ct,
        random_root=prev["causaltest"],
        scope="actual previous data reused for diagnosis only; no new evidence credit",
    ),
)
st(
    8,
    "Recompute observed occupancy mismatch from prior real trajectories",
    """Origin122 actual E vs T and X chose L63 times each, V36/26, vs 12/12 in independent random roots; more NN with lower match score. No causal attribution from frequency alone. F never improved R in72; D limited benefit; V strongest fixed random-root macro, STOP oracle often. Prioritize baseline reached distribution and second decision instead of depth-only NN extension.""",
    [D / "HISTORICAL123.json"],
)
st(
    9,
    "Specify runtime state, actual alternatives and validation",
    """Opt-in flags high bit31+bit28 new modes24-29, preserve older modes. Native method holds one actual Frontier119 across first and optional second slice, no oracle action labels in runtime. Receipt bin, mask and second choice; P/Q parity with S/R/V/F/D/U/J fixed counterfactuals; B/H table before decision. Training panels grouped 24/24, independent24, actual direct games EWM variant and conservative baseline fallback, same evaluator and B5 prefix. Record decision distortion and DR masking, cost-inclusive baseline tail, native RED/GREEN, focused tests and actual replay.""",
)
st(
    10,
    "Close theory and hand off actual bounded experiment",
    """R1-R10 done with exact source anchors and finite derivations. C1-C10 actual native implementation, reached panels, second/first fit, freeze, test and arena, audit, publish each. If no nontrivial table emerges, report degeneracy instead of retuning on test. No automatic next cycle.""",
)
