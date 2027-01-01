from checkpoint121 import *
import calibrate121 as cal
from collections import Counter

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin120-obligation-20261202",
    ).split()[0]
    == BASE
)
s = read(P120 / "SOURCE120.json")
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
    P120 / "REPORT120.json",
    P120 / "AUDIT120.json",
    P120 / "MATHHARNESS120.json",
    P120 / "PLAN120.json",
    P120 / "DIAGNOSTICS120.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN120 / "mcts_demo120",
    P110 / "MATHHARNESS110.json",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE121.json", src)
w = read(P120 / "MATHHARNESS120.json")
p = w["seq120_proposal"]["masses"]
w["seq121_proposal"] = dict(
    masses={
        "X": p["X"],
        "T": p["T"],
        "A": p["A"],
        "K": p["T"],
        "C": p["A"],
        "H": p["A"],
    },
    evidence_ids=[],
    scope="historical same-evaluator proposal prior; K cache-only T, C empirical conditional acquisition, H cache-only C. No prior success double count.",
)
write(D / "MATHHARNESS121.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock Origin120 and distinguish actual proof success from latent value",
    """Origin120 T lower query count but A not stronger; P2 frozen. Test empirical paid-slice success and work cost versus latent q, independent actual native action selection, and exact leaf memoization separately. Strong X/T/A, K=T+cache, C=conditional model, H=C+cache. Same B5 16 visits, logical proof cap128, exact readout. Native agents NOT_RUN serial fallback; no cross-path graph merge or new independent evaluator training.""",
    [D / "SOURCE121.json", D / "checkpoint121.py", D / "theory121.py"],
)
st(
    2,
    "Ground proper scoring, proof work and graph reuse",
    """Randall, Müller, Wei, Hayward Expected Work Search IJCAI2024 https://www.ijcai.org/proceedings/2024/774 (official abstract: combine win rate and proof size, expected computation to solve). Kaneko Parallel Depth First Proof Number Search AAAI2010 DOI 10.1609/aaai.v24i1.7551, proof/disproof numbers section: tree min/sum can overestimate shared DAG obligations. Gneiting/Raftery Strictly Proper Scoring Rules JASA2007 DOI 10.1198/016214506000001437 (official abstract/review); assess probability forecast against observed event. Read web primary bibliographic/abstract and Exa/Parallel excerpts, SciSpace indexed EWS. No external theorem imported without derivation. Wolfram verified Bernoulli Brier decomposition. Prior A120 actual slice records and T query economy are project evidence, not paper reproduction.""",
)
st(
    3,
    "Define outcome and physical/logical resource identities",
    """Root action sign s=-child goal g. At one admitted full 8-logical-query acquisition, observed category Y in {-1,0,+1,UNKNOWN} from root-perspective collapsed interval; exact opposite and draw distinct; UNKNOWN includes bounded inability, never opposite certificate. Cost K actual logical paid in1..8. Estimate conditional distribution and mean K from actual A120 selected slices only, not unselected counterfactuals. Fixed features goal, occupancy<=8, prior branch work0/1..31/>=32, current abstract work1/2..8/>8, sign-adjusted q>=0. 72 bins with goal-level Dirichlet .5 each, group shrink8 and goal cost shrink4 toward8. No model fit on previous causaltest; new panels fresh. No causal claim from retrospective forecasts.""",
)
st(
    4,
    "Construct six native policies and cache control",
    """X/T/A frozen. K same T scheduling, exact query cap and tree, request-local shared leaf cache. C same candidate set/incumbent ordering as A, choose feasible (i,g) by empirical expected hypothetical readout improvement per estimated actual query, stop if no positive net at price1/4096, only full 8 admissions when remaining>=8. H same C+cache, logical cost contract unchanged for paired parity. Cache full ordered masks(a,b), leaf oracle terminal+E5 fixed procedure, depth-independent leaf, UNKNOWN cached as distinct hit; no symmetry quotient or frontier merge. No cache across root requests. Need count logical Q and physical Q-hit separately. Price remains logical to isolate cache and controller; physical-price sensitivity secondary. Same two opponents and frozen evaluator, no learned test tuning.""",
)
st(
    5,
    "Derive certificate probability, proper loss and cache equivalence",
    """Let Z full current frontier, C=(i,g,B), event E_s exact certificate sign s returned within admitted slice. E_s implies V_i=s. Thus Pr(E_s|Z,C)<=Pr(V_i=s|Z,C), equality only if proof completes whenever sign true. In deterministic search with full state, both probabilities degenerate; empirical probability is conditional on compressed observed features over sampled states. For Bernoulli event p, E[(Y-q)^2]=p(1-p)+(q-p)^2, unique Brier minimizer q=p; latent q not proper for this different event. For each hypothetical exact sign s update arm i only and use actual exact readout r_s; D_s=max(0,mu'_{r_s}-mu'_r). Let G=sum_s Pr(E_s|z,C) D_s. One-step surrogate net G-lambda E K, equivalent positive gain/cost>lambda when cost>0. This is not full terminal VOC: ignores partial progress, selection shift and future computations. C uses actual predicted outcome categories and cost, not latent probability as success. FEP-inspired expected risk reduction minus paid work, IIT-inspired combined channels compared to goal-only; no literal Phi or biology. Gibbs proposal mass update separate.
For pure deterministic leaf f(a,b) with frozen rule/procedure and exact ordered key, cache lookup returns exactly f, including UNKNOWN. Induction on query order implies same tree states, intervals, work counts, selection and final readout at same logical budget. Q_phys=Q_log-H. Expected cache work advantage requires hit savings to exceed lookup/store overhead; no speedup from count alone. DAG sharing proof obligations changes min/sum counts (n paths to one leaf cost n vs union1); this cache only reuses leaf f, not proof-number graph. No claim of optimal graph proof cost.""",
    [D / "calibrate121.py", D / "math121.py"],
)
st(
    6,
    "Check event labels, cache scope and price contract",
    """Full slice only budget8 to avoid differing exposure; fit only earlier A chosen actions from dev and core arena, one D4 root representative, no opposite sign relabeled success. Group counts not independent slices. Source SHA and chosen fixed buckets. Actual prospective X/T/A/K/C/H, C may STOP or buy only challenger, H must match C exactly except work cost metadata. T/K parity includes exact path and all logical counters. Cache cost counts misses, not CPU; physical price sensitivity no policy change. Strong sparse hit-rate prior; preserve failure if overhead dominates. No cross-path DAG merge, unsupported game unchanged.""",
)
subprocess.run(
    [sys.executable, str(D / "math121.py")],
    check=True,
    stdout=(D / "THEORY_CHECK121.json").open("w"),
)
model = cal.run()
st(
    7,
    "Execute finite checks and fit historical actual paid-slice model",
    """Exact rational Brier and purchase identities, 256 finite deterministic memoization sequences incl UNKNOWN and shared leaf counterexample. Fit only actual A120 development and arena A moves, dedup D4 mover-relative root, test past causaltest excluded from fit. 72 bins fixed, group shrink8. Actual model and training receipts preserved; no outcome-based policy tuning. Prediction metrics retrospective only.""",
    [D / "THEORY_CHECK121.json", D / "MODEL121.json"],
)
ct = Counter()
sources = {}
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN120 / (split + "120.jsonl")
    sources[str(f)] = sha(f)
    for l in f.open():
        r = json.loads(l)
        for a in "TA":
            d = cal.decision(r["arms"][a]) or {}
            tr = [
                tuple(t[:2]) for p in d.get("proofs", []) for t in p.get("trace120", [])
            ]
            ct[a + "_logical"] += len(tr)
            ct[a + "_duplicates"] += len(tr) - len(set(tr))
write(
    D / "HISTORICAL121.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="exact duplicate leaf identity within historical root requests; full-map potential hits, not measured savings",
    ),
)
st(
    8,
    "Assess historical certificate prediction and cache opportunity",
    """Retrospective heldout A120 causaltest evaluates latent vs empirical binary target probabilities (Brier/log loss), actual paid cost MAE. Model trained before new experiment; historical test previously observed so not prospective. Duplicate leaf rates within T/A actual roots extremely sparse; cache experiment tests likely non-benefit explicitly. Do not weight count as proven speedup.""",
    [D / "HISTORICAL121.json"],
)
st(
    9,
    "Translate to native probability table and exact cache",
    """Opt-in bit26/30/29 combinations with bit28: K kind13, C kind14, H kind15. Shared request-local full-key map passed to Frontier119 only cached variants. Logical cap unaffected; hit avoids leaf oracle while preserving query and node order. Branch and slice receipt work hits/misses, empirical probabilities and cost prediction, score; independent Python replay uses frozen table. Actual paired roots, parity smoke, native cache collision/UNKNOWN test and same-root repeated timing, actual arena. Two prior scratch evaluator transfer if feasible; no N1 new training.""",
)
st(
    10,
    "Close theory and hand off actual scoped execution",
    """R1-R10 scoped complete with finite verification and historical fit. C1-C10 implement, actual RED/GREEN, fresh development/test and games, cost and audit, every stage publication. Serial only, no full CI/GPU, new training or cross-path graph merge. No automatic Origin122.""",
)
