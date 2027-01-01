from checkpoint114 import *
import random, collections as C
from reinvest114 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin113-sibling-20261202"
    ).split()[0]
    == BASE
)
s = read(P113 / "SOURCE113.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    origin110=git("rev-parse", "research/quartz-origin110-sequential-20261201"),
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
    P113 / "REPORT113.json",
    P113 / "MATHHARNESS113.json",
    P113 / "PLAN113.json",
    P113 / "TRAINLOCK113.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN113 / "mcts_demo113",
    P110 / "MATHHARNESS110.json",
    P110 / "R05_THEORY.md",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
for v in read(P113 / "TRAINLOCK113.json")["models"].values():
    assert sha(v["path"]) == v["sha256"]
    src["inputs"][v["path"]] = v["sha256"]
write(D / "SOURCE114.json", src)
w = read(P113 / "MATHHARNESS113.json")
p = w["seq113_proposal"]["masses"]
b = w["bank"]
old = read(P110 / "MATHHARNESS110.json")["seq110_proposal"]["masses"]
w["seq114_proposal"] = dict(
    masses={
        "V": p["B5"],
        "Q": p["B5"] * old["Q0"],
        "J": p["B5"] * old["KG1"],
        "K": p["B5"] * old["KG2"],
        "H": p["B5"] * b["ENTROPIC"] / 1024,
    },
    evidence_ids=[],
    scope="proposal weights for same B5 backend; Q readout, unpriced KG, cost-aware KG and predictive entropy; actual causal comparisons not prior score transfer",
)
write(D / "MATHHARNESS114.json", w)


def stage(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


stage(
    1,
    "Lock Origin113 and pivot from kernel work to NN-budget computation allocation",
    """N6: exact B5 backend frozen; Origin113 paired CPU ratio .981 and huge operation reductions but no decisive acceleration. Investigate active metacontroller on resident MCTS at hard physical NN upper cap, independent of visit cap. Same proof kernel and stopping for all new modes. Root known win from exact child stops; root cert existing early returns. Compare A1V no B5, B5V visit choice, B5Q posterior mean choice, B5J unpriced KG, B5K cost-aware KG, B5H predictive information/cost. Also fixed-visit B5 baseline. Actual matched upper cap, not necessarily identical realized NN or CPU; measure both. Serial only to prove resource bound, no N1 training this cycle, four existing scratch models for transfer not new independence. Native subagent unavailable, serial fallback.""",
    [D / "SOURCE114.json", D / "checkpoint114.py", D / "theory114.py"],
)
stage(
    2,
    "Synthesize primary finite-budget and decision-value literature",
    """Hay et al. Selecting Computations (2012), https://arxiv.org/abs/1207.5879; Sezener & Dayan Static and Dynamic Values of Computation in MCTS (2020), https://proceedings.mlr.press/v124/sezener20a.html: one-step and continuation-aware VOC depend on terminal action; optimality assumptions not imposed on nonstationary MCTS. Tolpin & Shimony MCTS based on simple regret (2012), https://scispace.com/papers/mcts-based-on-simple-regret-2ceo9n6q5o ; Kaufmann/Koolen MCTS by Best Arm Identification (2017), https://proceedings.neurips.cc/paper/2017/file/a6d259bfbfa2062843ef543e21d7ec8e-Paper.pdf: root BAI and confidence propagation, not iid root backups here. Li/Cheung Best Arm Identification with Resource Constraints (2024), https://proceedings.mlr.press/v238/li24c.html (search returned primary PDF https://proceedings.mlr.press/v238/li24c/li24c.pdf): heterogeneous resource allocation; finite cap here is deterministic. Tuisov Search as Computation Allocation preprint 2026 https://arxiv.org/abs/2607.27871 eqs 21-32: cost-constrained Bellman and difference between information and simple regret; checked excerpts, no novelty claim. Origin110 exact endpoint-model derivation and failures reused, now choose before root action rather than paid-tail duplicate. Exa/SciSpace/Parallel excerpts, not full theorem verification.""",
)
stage(
    3,
    "Separate exact resource invariants from surrogate posterior and solver semantics",
    """Fresh synchronous engine, root expansion at most one call, each serial iteration at most one evaluator call via expand_and_evaluate_in_place; exact rows equality measured externally, cache disabled. B>=1 integer requested iters interpreted as NN cap for opt-in mode; visit cap 4B. All new modes retain lower-tree QUARTZ selection, no legacy VOC halt or lock (different visit horizon), exact root win known from child terminal/proven value sign -v. Root all-legal-known can stop with best exact value. Root unknown vs known loss: unknown game value >=-1 so may discard known loss if another option exists; no statistical superiority implied. Only valid materialized candidate set; if progressive widening, restrict forced action to visible edge prefix, no proof all-known if candidate coverage incomplete. Exact game result versus search estimate separate. Temperature deterministic for tested arms; opt-in recommendation overrides sampling, report. NN cap does not bound CPU; cap on visits ensures zero-cost termination.""",
)
rng = random.Random(11420261202)
m = w["seq114_proposal"]["masses"].copy()
order = []
while m:
    x = rng.choices(list(m), weights=list(m.values()))[0]
    order.append(x)
    del m[x]
write(
    D / "MUTATIONS114.json",
    dict(
        order=order,
        seed=11420261202,
        variants={
            "V": "visit recommendation, standard root selection",
            "Q": "posterior mean recommendation, standard root selection",
            "J": "one-step KG, no resource normalization",
            "K": "KG / smoothed expected cost",
            "H": "predictive mutual information / smoothed expected cost",
        },
    ),
)
stage(
    4,
    "Construct resident root actions with shared solver and resource cap",
    """Root state n_i,w_i, exact child value if present, physical paid_i and attempts_i. Unknown q_i=w_i/(n_i+2) from symmetric pseudo-count; model next X in ±1 with p=(1+q)/2, updates q'=(w+X)/(n+3). V final visits, Q/J/K/H use same q readout, exact values override; exact win stops common. All use ordinary PUCT through first 16 visits, then J/K/H select one unresolved visible arm if score positive else standard PUCT. J score KG, K KG/(1/8+(paid+1)/(attempt+2)), H I(next;future)/(same cost). Estimate cost in NN rows plus positive visit floor, not measured CPU. Fixed constants chosen as bounded hypothesis, no fit after outcomes. Actual per-step selected index, before/after n,w, actual paid, predictor and score, choice before, current root solved count. Compare exact same root budget and backend to Q. No oracle in runtime.""",
    [D / "MUTATIONS114.json"],
)
stage(
    5,
    "Derive pathwise NN budget, exact winning stop, KG and information acquisition",
    """# Reinvestment theory
1. Each fresh serial search has c0 in {0,1} paid root evaluation. At each iteration admit only if C_t<B and t<4B. By engine call graph, delta C in {0,1}; integer C_t<=B-1 implies C_{t+1}<=B, induction. Zero-call iterations cannot run forever because visit cap. For root terminal no iteration. Bound is on evaluator calls, physical rows require hook equality; no parallel or CPU cap claim.
2. Exact child terminal/proven value v from side-to-move opponent implies root action value -v. If v=-1 then action is minimax optimal (range [-1,1]); no additional evaluation can improve minimax value, regardless of visit count. For all legal children exact, choose max -v. Known loss -1 weakly dominated by every alternative; dropping it cannot reduce optimal minimax value, but not guaranteed empirical payoff vs weak opponent (loss exploitation). Existing root certificates remain common where flags enable. This is a new root readout relative to B5 visit-only baseline; separate from KG effect.
3. Unknown endpoint model q=s/(n+2), predictive plus probability (1+q)/2, q_plus=(s+1)/(n+3), q_minus=(s-1)/(n+3). Martingale E q'=q since E X=q. Given other best M_i, expected simple-regret reduction under calibrated independent model is g_i=p max(M_i,q_plus)+(1-p)max(M_i,q_minus)-max(M_i,q)>=0 by convexity. Derive from tower property for Bayes simple regret: E max true action values cancels, only max posterior means remains. When both endpoint values same side of M_i, g_i=0 (except equality), no myopic value even with uncertainty. Exact known values never updated. Not iid MCTS model; empirical calibration checked separately. For possible at most r additional backups [-1,1], q lies [(s-r)/(n+2+r),(s+r)/(n+2+r)], monotonic endpoints; not a global minimax certificate. Wolfram checked quotient difference (n-g)r/[n(n+r)], positive when g<=n; rational enumeration independently checks bounds.
4. Resource price c_hat=(paid+1)/(attempt+2), regularized denominator c_hat+1/8. The posterior mean is a Laplace-smoothed Bernoulli rate only under conditional iid; actual used as adaptive cost proxy. KG/cost is not general optimum for finite nonstationary budget; exact dynamic Bellman over full tree state remains unimplemented. J vs K tests marginal normalization. H entropy of future endpoint predictive probability: I=H((1+q)/2)-E H((1+q')/2)>=0 by concavity. Conditional model gives mutual information of two draws from common latent Bernoulli; can rank arms differently from decision loss. H is not literal FEP or IIT. Compare actual results. Gibbs distribution over actions p_i proportional exp(beta(g_i-lambda c_i)) yields entropy-regularized expected utility optimum via KL; deterministic argmax is low-temperature limiting rule, ratio is a separate heuristic. Proposal masses updated from evidence, not runtime thermodynamics.
5. Exact headroom theorem for optional control: for fixed state, baseline action and alternatives with actual paired continuation utility U, best fixed choice vs statewise oracle gain E max U_c - max E U_c>=0; no positive gain guarantee. If adaptive model errors bounded eps uniformly, loss vs oracle <=2eps via add/subtract estimates. Actual policy advantage must be measured with same solver/cap and held-out families; root score and cost prediction are diagnostics, not direct payoff label.
""",
    [D / "reinvest114.py"],
)
stage(
    6,
    "Adversarially check budget, readout and nonstationary model boundaries",
    """Root expansion accounted, no iteration if cap=1 already used, no root edge means break. Existing root certificate may return zero calls and no reinvest receipt, audit as separate reason. Visible indices stable under materialization append, forced root only if still visible; same backend for all modes. All-known stop requires candidate_count and legal_count equality, not merely current visibility. Use actual terminal/proof values only, never convert unknown to zero proof. PUCT and final Q readout may differ; Q readout control isolates that. No parallel execution under flags (force effective serial, receipt). Exact solver win does not prove faster win or human cognition. Equal upper caps not equal realized cost when exact early stops. Price floor chosen for positive CPU proxy, no CPU promise. Information counterexample search exact. No need to impose additional proof kernel change.""",
)
subprocess.run(
    [sys.executable, str(D / "reinvest114.py")],
    check=True,
    stdout=(D / "THEORY_CHECK114.json").open("w"),
)
stage(
    7,
    "Check exact endpoint KG, finite intervals and all binary cost paths",
    """Actual rational enumeration over two-arm states n<=7, all future bounded endpoint backup counts r<=4, and all binary 12-step cost paths cap1..8. Check martingale, nonnegative KG, interval inclusion, resource cap and strict disagreement of information and KG. Preserve exact witness and counts. Model only, not actual game strength.""",
    [D / "THEORY_CHECK114.json"],
)
# Real prior actual per-move accounting; measure how often existing B5/T5/E5 visits were paid.
ct = C.Counter()
by = C.defaultdict(C.Counter)
srcs = {}
for f in sorted(RUN113.glob("dev/*.jsonl")) + sorted(RUN113.glob("arena/*.jsonl")):
    srcs[str(f)] = sha(f)
    for l in f.open():
        g = json.loads(l)
        for r in g["moves"]:
            arm = (g["x"] if r["side"] == "X" else g["y"]).split("@")[0]
            if arm not in ("B5", "T5", "E5", "M5", "F3", "S5"):
                continue
            t = r["it"]
            c = r["ec"]
            assert r["rows"] == c
            by[arm].update(
                moves=1,
                calls=c,
                visits=t,
                zero_calls=int(c == 0),
                below32=int(c < 32),
                below64=int(c < 64),
                free_visit_lower=int(max(0, t - c)),
            )
            ct.update(moves=1, calls=c, visits=t)
write(
    D / "HISTORICAL114.json",
    dict(
        counts=dict(ct),
        arms={k: dict(v) for k, v in by.items()},
        sources=srcs,
        scope="actual previous root receipts; free_visit_lower counts at least t-c, excludes initial root accounting; below-cap headroom descriptive not causal",
    ),
)
stage(
    8,
    "Measure actual historic NN versus visit headroom",
    """Reuse actual Origin113 core moves to count realized visit/NN headroom at caps32/64. Do not infer strength from arithmetic. Adopt serial cap experiment, strong fixed-visit control and matched B5 budget controls. N1 new training deferred: four frozen Origin113 scratch checkpoints transfer across seeds/teacher policies only, no population generality.""",
    [D / "HISTORICAL114.json"],
)
stage(
    9,
    "Map metacontroller to actual resident root iteration and receipts",
    """Add separate reinvest114 module and explicit flags32768/65536/131072/262144/524288, mutually exclusive. V/Q/J/K/H. Server execute_search Quartz path runs serial cap regardless requested threads, reports effective1. New engine loop uses existing root/subtree MCTS, scratch, expand/eval/backprop, exact per-step cost accounting. Root index override only visible, no changes to normal select calls. Store final recommendation and receipt (steps, cap, initial, actual, reason, root exact status); best_move consumes it only for opt-in completed search. p2bench flags with B5 base23+8192 and A1V no proof. Fix root cap before experiment; all games same evaluator and deterministic serial. C1-C10 actual implementation/verification, no default changes.""",
)
stage(
    10,
    "Close theory and hand off active budget controller",
    """R1-R10 scoped theory completed. Implement and run actual serial NN cap and active allocation, compare fixed visit baseline, Q-only, unpriced and priced KG, information. Fresh paired development/arena; same model and cap, record actual physical cost. Measure actual predictor calibration, compare transfer on four frozen models. No full CI, parallel cap, equal CPU constraint or new P2 confirmation. No automatic next loop.""",
)
