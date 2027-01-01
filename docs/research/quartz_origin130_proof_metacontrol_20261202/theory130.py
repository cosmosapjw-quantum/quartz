from checkpoint130 import *
import subprocess

notes = [
    [
        "R02",
        "Read FRG and primary literature",
        "FRG Quartz PDF SHA256 e22c7c2e029bab6bdd3942881b58a2f554fd7a8e929ee809bc53a62a04ba2151 pp9–10 Eq2–3 interval and robust regret, p13 no invented N/W, p16 reverse edges and rule-state vs NN identity, pp29–30 theorem IX.1 requires fixed tags; pp32–37 guard data 19/115 roots, F 914→878, E 797→787. Foundations PDF SHA256 efc8844c55d64e821432f1b354223b5b1009d5df5d83361c76969fc9a04851e6 pp104–105 Eq316–321 joint debit/transition law; pp106–107 Eq325–327 innovation contrast vs MI. Winands et al 2008 §4.1–4.3 https://staff.ru.is/yngvi/pdf/WinandsBS08.pdf already uses solved values and warns changed selection biases estimates; Cazenave/Saffidine 2010 score-bounded MCTS https://scispace.com/papers/score-bounded-monte-carlo-tree-search-3e69psxdmd ; Hay et al 2012 https://proceedings.mlr.press/r10/hay12a.html decision quality; Friston et al 2015 https://pubmed.ncbi.nlm.nih.gov/25689102/ epistemic value. Novelty not asserted. Reuse Origin111 proof, Origin119 interval, D129 strict graph; avoid count replay as evidence.",
    ],
    [
        "R03",
        "Establish exact and empirical domains",
        "Finite deterministic alternating free 7x7 k4, WDL side to move, no cycles or stochastic transition. I(s) integer endpoints in {-1,0,1}, unknown [-1,1]; child action [-U,-L]. All legal moves required; node bounds independent of NN, N/W/M2. Exact terminal metadata trust existing rule implementation, independent audit planned. Strict full neural history identity for graph, not necessarily minimal game identity. No runtime posterior claim.",
    ],
    [
        "R04",
        "Construct regret and entropy alternatives",
        "Candidate B physical-capped graph PUCT; P exact interval sidecar, stop root singleton with witness and skip solved/dominated; Q root robust decision relevance D=0 even if value unknown, strict dominance gate; future Gibbs meta-policy pi proportional rho exp((E[dR]-lambda E[c])/T) for affordable actions, payoff units T, cost conversion lambda. Hartley H0=ln cardinality WDL support, not IIT Phi. Example A=[0,0], B=[-1,1], C=[-1,0]: B exact query resolves decision all outcomes, C does not. H alone insufficient when A=[1,1]. Compare P/Q with B not equivalence to PUCT traces.",
    ],
    [
        "R05",
        "Derive sound bounds and certificate",
        "For every a, l_a<=V(a)<=u_a. Negamax gives L=max(-Uchild), U=max(-Lchild). By max monotonicity sound; nested refinements L nondecreasing U nonincreasing. D(a)=max(0,max_{b!=a}u_b-l_a) bounds V*-V(a); D=0 certifies optimal action (not unique). R=min D decreases for nested intervals. If L=U then an action attaining L is exact witness. Strict dominated u_a<max l_b preserves all optimal moves. In WDL DAG ≤4 endpoint strict changes/node, propagation O(sum indegree) ignoring registration scans. Cost residual B-C-h+avoided increases iff overhead h<=avoided, extra work affordable only if cost fits. Q/W pseudo update with N=10,W=-2,v=1,k=100 gives .891 vs -.2; even equal means falsely increments evidence.",
    ],
    [
        "R06",
        "Independent proof audit",
        "Native worker proof: 11110 finite enclosing profiles, 5320 weak dominance, 3954 exact root witness; 1000 DAGs 63726 reveals 127079 monotonicity assertions, independent reverse topological closure. Worker frg_source: 216 profiles, 648 sharp regrets, 1000 strict prune checks, 3375 nested refinements. Limits: cycle excluded; extra turn needs + sign; pass must be represented; full terminal check; no claim universal policy speed or equality. Wolfram FullSimplify[Max[0,u-l]>=Max[0,up-lp], assumptions nested] True. Theorem IX.1 fixed tags cannot be reused if sidecar refines during path.",
    ],
    [
        "R07",
        "Execute finite discriminating check",
        "Independent parent enumeration stored THEORY130.json and math130.py, checked exact regret sharpness and negamax enclosure. This is mathematical finite validation, not Rust gate.",
    ],
    [
        "R08",
        "Admit constructive candidate",
        "Adopt exact sidecar and strict dominance; Q decision-only stop, P singleton stop. Preserve original graph baseline and adaptive117 separately; new experiments bypass legacy post-search proof overlay to isolate treatment. Root fallback must exclude certified losses when alternative lower bound strictly greater. Evidence is formal and bounded; no P2 claim.",
    ],
    [
        "R09",
        "Bind equations to computational contract",
        "Sidecar keyed by [u64;3] from contract129::next; entry holds interval and full child keys plus reverse parents; observe on materialization, propagate only monotone tightenings; no empirical writes; root exact decision reports proof witness. Graph selector consumes read-only admissibility and baseline PUCT score. Physical NN cap b, root call separately, maximum 4b real visits, no cache in primary; B/P/Q same cap and same baseline root-cert.",
    ],
    [
        "R10",
        "Freeze theory and resume coding",
        "R1–R10 complete for scoped claim; C1 begins trial of B/P/Q. Drift: original 15f3a198 docs/CONTROLLER_NOTES separated controllers; 3bcaa435 pre-QUARTZ corpus; 7241ad0c THESIS P1 expected regret/cost, P2>=30% vs A1 with noninferiority, P3 emergent human-GM signature, P4 CPU cost. Preserve all, no promotion. Source FRG exact information and decision value integrated, FEP/IIT analogy no literal claim.",
    ],
]
for stage, title, body in notes:
    files = [md(stage + ".md", "# " + stage + " — " + title + "\n" + body)]
    if stage == "R07":
        z = subprocess.check_output([sys.executable, str(D / "math130.py")], text=True)
        (D / "THEORY130.json").write_text(z)
        files.extend([D / "math130.py", D / "THEORY130.json"])
    if stage == "R10":
        files.append(Path(__file__))
    credit(
        stage + "_evidence",
        {"P": 0.025, "Q": 0.025} if stage == "R07" else {},
        1 if stage == "R07" else 0,
    )
    commit(stage, title, files)
