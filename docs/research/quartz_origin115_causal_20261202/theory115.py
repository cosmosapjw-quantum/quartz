from checkpoint115 import *
import random, collections as C
from causal115 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin114-reinvest-20261202"
    ).split()[0]
    == BASE
)
s = read(P114 / "SOURCE114.json")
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
    P114 / "REPORT114.json",
    P114 / "MATHHARNESS114.json",
    P114 / "PLAN114.json",
    P114 / "AUDIT114.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN114 / "mcts_demo114",
    P110 / "MATHHARNESS110.json",
    P113 / "MATHHARNESS113.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE115.json", src)
w = read(P114 / "MATHHARNESS114.json")
p = w["seq114_proposal"]["masses"]
b = w["bank"]
w["seq115_proposal"] = dict(
    masses={
        "F0": p["V"] / 2,
        "F1": p["V"],
        "N0": p["V"] / 2,
        "N1": p["V"],
        "PF": p["V"] * b["GUARD_REUSE"] / 1024,
        "PN": p["V"] * b["GUARD_REUSE"] / 1024,
        "K": p["K"],
    },
    evidence_ids=[],
    scope="exact readout/resource factorial and known-loss exclusion; K historical proposal retained, not activated in this bounded causal study",
)
write(D / "MATHHARNESS115.json", w)


def stage(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


stage(
    1,
    "Lock Origin114 and causal factorial objective",
    """Origin114 is authority, P2 native scoped EXIT1 success unchanged. Separate resource (fixed visits vs hard NN cap), exact readout+early exit, and root solved-loss pruning. Same B5 proof kernel, standard PUCT and visit recommendation; compare six new modes F0/F1/N0/N1/PF/PN. Actual common-tail counterfactual interventions at same starting board: fixed prefix F1@16, F1@32, N1@16, PN@16. Measure terminal payoff and total own physical NN including root and tail; price 1/128 payoff per row fixed before new data. Compare all, no oracle in runtime. Native subagents unavailable, serial fallback. N1 evaluator generality and parallel hard cap remain separate.""",
    [D / "SOURCE115.json", D / "checkpoint115.py", D / "theory115.py"],
)
stage(
    2,
    "Ground solved-branch elimination and causal computation-value comparison",
    """Winands/Bjornsson/Saito MCTS-Solver (2008), DOI 10.1007/978-3-540-87608-3_3; abstract https://scispace.com/papers/monte-carlo-tree-search-solver-lowjzbqo8m ; solved values change selection/backprop; current controller only masks root certified losses, not full recursive solver. Baier/Winands Minimax Hybrids (2015) https://dke.maastrichtuniversity.nl/m.winands/documents/paper%2049.pdf: exact propagation needs proof of all children for loss. Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html motivates decision-dependent dynamic VOC. Shperberg/Shimony/Felner UAI2017 https://proceedings.mlr.press/r15/shperberg17a.html, section 5.1 excerpt: batch computation amortizes metalevel work; no independence or greedy optimality transported. Origin109-110 paired realized utility identity and nonmyopic witness reused, here whole-root continuation rather than duplicate paid tail. Primary abstract/excerpts via web/Exa/Parallel, SciSpace record; no full theorem or priority claim.""",
)
stage(
    3,
    "Fix game value, proof knowledge and budget interventions",
    """Free Gomoku7 k4, serial fresh B5 engine. All six share existing pre-root certificate and exact internal proof leaves, lower tree unchanged. F fixed t<=B (B=32 main), no hard NN cap beyond B+1 initial root included. N hard NN C<=B (B=16), t<=4B. Raw readout exactly last-tie max committed visits, no new exact stop; exact readout first known winning action, all-legal-known max exact, otherwise exclude proven loss and max visits with identical tie convention. Prune only known root loss if at least one visible non-loss, never drop unknown as if proven; if no viable visible preserve original. Root certificate common external shortcut. NN counts and CPU cost separate; not matched realized cost. Same fresh deterministic request and tail evaluator, no reused search tree after actual board move.""",
)
rng = random.Random(11520261202)
m = w["seq115_proposal"]["masses"].copy()
order = []
while m:
    x = rng.choices(list(m), weights=list(m.values()))[0]
    order.append(x)
    del m[x]
write(
    D / "MUTATIONS115.json",
    dict(
        order=order,
        seed=11520261202,
        variants={
            "F0": "fixed visits, raw readout",
            "F1": "fixed visits, exact readout and stop",
            "N0": "NN cap, raw readout",
            "N1": "NN cap, exact readout and stop",
            "PF": "F1 with root loss exclusion",
            "PN": "N1 with root loss exclusion",
            "K": "prior cost KG reserved, not tested as extra threshold",
        },
    ),
)
stage(
    4,
    "Construct factorial and common-tail counterfactual operators",
    """Use F0/F1/N0/N1 two-factor design and PF/PN nested pruning. Direct paired games for each factorial contrast and pruning vs matched control. No assumption paired head-to-head scores equal policy value under common opponents; factorial interaction computed only common-tail outcomes on same root if all four observed (include F0@32,N0@16). Intervention root requests F1@16 (prefix), F0@32, F1@32, N0@16,N1@16,PN@16, PF@32; check exact resident prefix receipt parity (common path until first different stop/pruning; no forced KG). Tail policy fixed V114 B5 NN16 for both sides, same board and mover; deduplicate identical first move within root. Record actual terminal payoff Y in {-1,0,1}, own tail rows, opponent rows, root rows/CPU, all actions. Fixed utility U=Y-(Croot+Ctail)/128; price sensitivity 0,1/256,1/64 secondary. Same action => same tail via memoized actual execution, no double counting. Development and prospective root banks disjoint.""",
    [D / "MUTATIONS115.json"],
)
stage(
    5,
    "Derive exact action dominance and paired computation utility",
    """# Exact root exclusion
For deterministic zero-sum bounded game, root action values v_i in [-1,1]. A sound certificate v_i=-1 implies max_{j!=i} v_j>=v_i whenever at least one alternative exists. Hence any nonempty set of alternatives that removes only proven losses preserves the optimal minimax value, including when all alternatives also lose. If all visible are losses, keep them rather than empty selection (unmaterialized actions may be relevant). If a known +1 exists, it is optimal; if all legal actions known choose max. Exact solved value not equal expected payoff vs fallible opponent. Conditional on state and certificate, H(v_i|z)=0, I(v_i;X|z)=0 for any subsequent backup X. Repeated exact backup -1 changes count n,w but adds no information about v_i. It can still change PUCT statistics and recommendation, so removing it is not a trajectory parity theorem. It changes root prior normalization/visit effects only through selected arm, no claim on empirical strength. Wolfram Max[-1,x,y]==Max[x,y] under bounds returned True.
# Causal continuation functional
For same physical board s, deterministic computation policy c outputs a_c, root cost K_c. Fix continuation policy pi for both players and common realized continuation for identical action; Y(s,a),T(s,a) own continuation rows. U_c=Y(s,a_c)-lambda(K_c+T(s,a_c)). With J=1[a_c != a_0], Delta U=-lambda(K_c-K_0)+J[(Y_c-Y_0)-lambda(T_c-T_0)]. This is pathwise identity; if J=0 and K_c>=K_0, extra computation cannot improve this utility. Action flip necessary for gross payoff effect, not sufficient. Difference in local NN cost is not total own cost. Common-tail paired intervention, not observed chosen-action prediction; costs include actual root runs. Same-tail reuse only for exact state/action/model/policy/seed identity. For finite action family, E max U_c>=max E U_c. Two-action oracle gain min(E Delta_+,E (-Delta)_+). Empirical oracle is descriptive upper bound on this sample, not deployable strategy. If conditional expected utilities estimated with sup error epsilon, argmax loss<=2epsilon by triangle. No independent reward assumption. Factorial interaction under common tail for resource N/F and exact E/raw: (U_N1-U_N0)-(U_F1-U_F0), paired within root; head-to-head score contrasts don't directly identify this. Stop with no new information only under same decision objective and cost assumptions.
# Statistical/ cognitive interpretation
For fully certified values, repeated backup is redundant conditional information, not necessarily zero work for heuristic search; proof-aware metacognition constrains computation action space. FEP-inspired expected decision risk plus energetic cost; IIT-inspired dependence of joint choices, not biological free energy or Phi. Entropy of proposal distribution and Gibbs softmax of expected U/cost as a mutation prior, not forced runtime objective. Origin110 dynamic KG/Bellman preserved for future conditional causal fit; this experiment tests actual headroom before fitting. Exact readout and pruning are distinct operators, not another proxy threshold.""",
    [D / "causal115.py"],
)
stage(
    6,
    "Check adversarial cases and resource/causal semantics",
    """Minimax preservation only in unrestricted two-player zero-sum game with sound exact values; not win rate vs weak opponents, tie rules, faster wins, or unseen proof. Visible pruning must ensure one eligible edge, no all-known from incomplete materialization. F initial root cost can be B+1; N strictly cap includes root; fixed prior root certificate may consume zero NN. Same tie last index for F0/F1 whenever no exact exclusion. Pre-root certification still active in raw: isolates only new root readout, not all solver. Exact readout+early stop bundled in factor; separate stopping contribution may need later factorial. Prefix parity only F0/F1/N0/N1 before earlier exit, when identical actual deterministic selections. Counterfactual common-tail result conditional on chosen tail policy, not true minimax. Dedup aliases use one actual tail, report unique evidence IDs. CPU actual but no hard cap.""",
)
subprocess.run(
    [sys.executable, str(D / "causal115.py")],
    check=True,
    stdout=(D / "THEORY_CHECK115.json").open("w"),
)
stage(
    7,
    "Execute exact finite completion and utility checks",
    """Independent Python enumeration of 2..4-arm ternary values including unknown completions and all visit patterns; verify loss exclusion and exact readout, paired cost identity and finite oracle inequality. Counts in THEORY_CHECK115.json. No empirical strength implication.""",
    [D / "THEORY_CHECK115.json"],
)
by = C.defaultdict(C.Counter)
sources = {}
ct = C.Counter()
for split in ("dev", "arena", "transfer"):
    for f in sorted((RUN114 / split).glob("*.jsonl")):
        sources[str(f)] = sha(f)
        for l in f.open():
            g = json.loads(l)
            for z in g["moves"]:
                r = (z.get("meta") or {}).get("reinvest114")
                if not r:
                    continue
                t = r["steps"]
                a = by[str(r["mode"])]
                a.update(
                    searches=1,
                    steps=len(t),
                    free=sum(not x["nn"] for x in t),
                    exact_loss=sum(x["exact"] and x["q"] == -1 for x in t),
                    repeat_loss=sum(
                        x["exact"] and x["q"] == -1 and x["n_before"] > 0 for x in t
                    ),
                )
                ct.update(
                    searches=1,
                    steps=len(t),
                    free=sum(not x["nn"] for x in t),
                    repeat_loss=sum(
                        x["exact"] and x["q"] == -1 and x["n_before"] > 0 for x in t
                    ),
                )
write(
    D / "HISTORICAL115.json",
    dict(
        counts=dict(ct),
        modes={k: dict(v) for k, v in by.items()},
        sources=sources,
        scope="all actual Origin114 game receipts, descriptive; repeated loss not independent causal utility or necessarily avoidable under old PUCT",
    ),
)
stage(
    8,
    "Quantify actual repeated certified-loss work",
    """Re-read all 624 Origin114 actual game receipts, count known loss visits, repeated certified-loss visits, and zero-paid steps by policy. Actual prior evidence shows potential overhead; cannot count saved visits automatically. Adopt root pruning as separate active computation exclusion; no arbitrary policy-fit loop. Preserve prior K for future acquisition tests.""",
    [D / "HISTORICAL115.json"],
)
stage(
    9,
    "Translate exact filter, resource contracts and tail utility to native code",
    """New opt-in bits marker 1048576, fixed2097152, raw4194304, prune8388608, on V114+B5. Existing Origin114 modes unchanged. select_core new boolean root loss filter, default false; skip loss only with eligible visible alternatives and no forced root. Exact-on/off visit readout function shares tie rule. Native run loop reuse resident scratch/cost receipts, record new contract fields and actual filtered decision. Fixed/NN caps distinct. New p2bench arms, actual RED/GREEN. Paired tail runner with actual native root actions, deterministic continuation, own/opponent physical cost, explicit terminal check and no action result selection.""",
)
stage(
    10,
    "Close theory and hand off native factorial and causal work",
    """R1-R10 scoped complete. Freeze new panels, implement exact opt-in root filtering and readout/resource factorial, execute actual direct comparisons and common-tail counterfactuals on fresh roots, check terminal and cost replay, publish each stage. N1 independent evaluator training deferred, no parallel/GPU or P2 generality assertion. Native subagent NOT_RUN, serial fallback. No automatic next loop.""",
)
