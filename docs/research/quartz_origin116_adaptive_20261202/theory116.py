from checkpoint116 import *
from math116 import *
import collections as C

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin115-causal-20261202"
    ).split()[0]
    == BASE
)
s = read(P115 / "SOURCE115.json")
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
    P115 / "REPORT115.json",
    P115 / "MATHHARNESS115.json",
    P115 / "PLAN115.json",
    P115 / "AUDIT115.json",
    P115 / "GATELOCK115.json",
    P115 / "GATE_TEST115.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN115 / "mcts_demo115",
    P110 / "MATHHARNESS110.json",
    P110 / "R05_THEORY.md",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE116.json", src)
w = read(P115 / "MATHHARNESS115.json")
p = w["seq115_proposal"]["masses"]
old = read(P110 / "MATHHARNESS110.json")["seq110_proposal"]["masses"]
w["seq116_proposal"] = dict(
    masses={
        "P": p["F1"],
        "C": p["F1"],
        "F": p["K"] * old["KG2"],
        "A": p["K"],
        "R": p["F1"] / 2,
        "U": p["F0"],
    },
    evidence_ids=[],
    scope="inherited proposal masses, not probabilities; prefix stop, continue, focused block, learned allocation, exact readout-only and raw control",
)
write(D / "MATHHARNESS116.json", w)


def stage(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


stage(
    1,
    "Lock Origin115 and choose deeper causal allocation",
    """P2 scoped EXIT1 evidence frozen; Origin115 prefix16 wins mean utility dev/test; nonzero oracle headroom .118/.129 for fixed extra16, previous gate collapsed STOP. New same-B5 native experiment: independently isolate exact readout and early stop, implement finite STOP/CONTINUE/FOCUS decision at 16 resident visits, prospective causal labels on fresh 4/6/8/10/12/14 stone nonterminal boards, deploy fit only from development. Same evaluator and tail, cost price1/128 unchanged, no P2 generalization or N1 training. Native subagents NOT_RUN, serial fallback.""",
    [D / "SOURCE116.json", D / "checkpoint116.py", D / "theory116.py"],
)
stage(
    2,
    "Synthesize nonmyopic and learned metareasoning literature",
    """Hay et al. Selecting Computations (2012) https://arxiv.org/abs/1207.5879 metalevel MDP computation reward -c, stopping reward max expected arm utility; blinkered approximation restricts future computation choices. Sezener/Dayan (2020) https://proceedings.mlr.press/v124/sezener20a.html dynamic VOC includes future computations and non-immediate action, not iid MCTS optimality here. Shperberg/Shimony/Felner (2017) https://proceedings.mlr.press/r15/shperberg17a.html batch VPI and amortized selection cost; not general submodularity. Callaway et al. (2018) https://proceedings.mlr.press/r16/callaway18a.html learns metalevel selection with bounds on information value; our fit instead directly uses paired terminal utility, small linear shrinkage, no BMPS reproduction. Primary excerpts via web/Exa/Parallel, SciSpace record; exact beta algebra independently derived. Original Origin110 nonmyopic witnesses and Origin115 causal labels reused as problem evidence, not duplicate training credit.""",
)
stage(
    3,
    "Fix calculation actions and actual continuation objective",
    """Same unrestricted Gomoku7 k4, EXIT1, B5 internal proof, resident serial visit horizon. P exact stop/readout 16 visits; C same prefix then 32; F same prefix, at16 choose visible unknown arm maximizing two-step endpoint KG/(0.125+smoothed cost), if strictly positive force same arm next two iterations, then ordinary selection to32. A chooses P/C/F at16 using learned conditional net utility (STOP zero); solved roots always stop before gate. R exact readout but no new early stop (32), U raw visit readout no new early stop (32). Old pre-root certificates shared, exact R/C comparison isolates new early stop conditional on same exact readout. Root budget cost <=33 physical calls incl root; no hard CPU cap. For every root actual terminal tail B5V_t1@16 for both sides, fresh tree, same action alias reuse, U=Y-(root rows+own tail rows)/128. Roots stratified by stone count and exact unknown property, not representative game distribution. Deep board identities D4 distinct from known prior starts and sampled prior trajectories; no population inference.""",
)
rng = random.Random(11620261202)
m = w["seq116_proposal"]["masses"].copy()
order = []
while m:
    x = rng.choices(list(m), weights=list(m.values()))[0]
    order.append(x)
    del m[x]
write(
    D / "MUTATIONS116.json",
    dict(
        order=order,
        seed=11620261202,
        variants={
            "P": "STOP16",
            "C": "CONTINUE32",
            "F": "two-step focus then continue",
            "A": "conditional utility decision P/C/F",
            "R": "exact readout only at32",
            "U": "raw readout at32",
        },
    ),
)
stage(
    4,
    "Construct focus and adaptive mutations with same prefix",
    """Feature vector at exact resident 16-visit checkpoint: [1, occupied/49, paid/17, visit gap/16, known/materialized, best/rival signed surrogate gap/2, max two-step KG]. All scaled bounded; q gap nonnegative if use top two q among viable; visit gap computed among viable materialized arms. Use same function in Rust and independent Python feature replay from snapshot. Development fit separate ridge regressions for DeltaU_C, DeltaU_F vs P, intercept regularized weakly (0.25), slopes 2.0. Compare intercept-only, resource subset and full joint in heldout descriptively, native gate uses frozen full model. Choose max(0, predictedC, predictedF), ties STOP then C then F. Solved early roots no new action. Model generated as constants with exact input hash, pre-fit binary zero coefficients and final binary after freeze; compare unchanged controls before/after. No test-derived threshold or training on final panel.""",
    [D / "MUTATIONS116.json"],
)
stage(
    5,
    "Derive two-step acquisition and robust causal controller bound",
    """For unknown arm n,w, beta parameters a=(n+2+w)/2,b=(n+2-w)/2 positive for bounded signed backups. q=w/(n+2). Under endpoint predictive model, two draws have probabilities p++=a(a+1)/D,p+- or -+=2ab/D,p--=b(b+1)/D,D=(a+b)(a+b+1). Their posterior means are (w+2)/(n+4),w/(n+4),(w-2)/(n+4). Let M be maximum of other current arm estimates, f(x)=max(M,x). g2=E f(q2)-f(q), g1=E f(q1)-f(q). Martingale E(q2|q1)=q1 and convexity imply g2>=g1>=0. Exact rational check finds strict g1=0<g2; nonmyopic potential, not proof that actual MCTS rewards iid or repeated focus helps. Select largest g2/(positive cost proxy), two forced visits then standard PUCT. Actual cost and output measured.
For fixed future tail pi, prefix state z, d_c=E[U_c-U_P|z]. Optimal among finite actions max(0,d_C,d_F). With estimates error bounded eps over two alternatives, argmax expected regret<=2eps by adding/subtracting estimates; STOP has exactly zero marginal value. No guarantee epsilon small or sufficient features. If same terminal action and more root rows, extra compute cannot improve U; actual causal labels use terminal payoff and own tail cost, not flip itself. Ridge objective sum_i (d_i-x_i^T b)^2+b^T diag(.25,2,...,2)b has unique minimizer from positive-definite normal matrix; freeze coefficients before test. Conditional on the complete deterministic state, information about already known exact values is zero; conditional on compressed z, action choice remains uncertain. FEP-inspired cost/risk balance and IIT-inspired joint features tested against resource-only and intercept, not literal biological free energy/Phi. Gibbs proposal distribution over policies reflects evidence, separate from runtime. Wolfram checked two-step predictive identity a/(a+b); independent Fraction checks carry result.""",
    [D / "math116.py"],
)
stage(
    6,
    "Check proof and learning boundaries",
    """Unknown actions never treated as exact; exact stop common P/C/F/A, raw R/U no early stop, readout R exact U raw; R vs U same prefix and exact costs for deterministic path, C vs R common prefix until exit. Focus only visible and still unresolved; if exact stop or edge invalid abort block. Root materialization identity stable. Gate inputs only t16 information, no outcomes or future costs. Feature max g2 model only; actual terminal utility labels are conditional on fixed tail and state distribution. Separate dev/test D4 identities; later states may overlap. No forced rollout on solved states. P/C/F same prefix means actual native adaptive can be compared to offline chosen branch using same input and receipts, not rerun oracle. Prior Origin115 all-stop result can recur; not blocker.""",
)
subprocess.run(
    [sys.executable, str(D / "math116.py")],
    check=True,
    stdout=(D / "THEORY_CHECK116.json").open("w"),
)
stage(
    7,
    "Execute exact beta-binomial and decision bound checks",
    """Enumerate bounded integer signed backup endpoint states n<=8, compare recursion to closed two-step formula, martingale, Jensen monotonicity, nonmyopic witnesses, finite decision-error and alias utility identity. Actual counts in THEORY_CHECK116.json. Independent reference only; production behavior to test in C.""",
    [D / "THEORY_CHECK116.json"],
)
# Previous actual root interventions, conditional headroom using exact stored outcomes.
ct = C.Counter()
by = {}
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN115 / (split + "115.jsonl")
    src["inputs"][str(f)] = sha(f)
    c = C.Counter()
    for l in f.open():
        r = json.loads(l)
        z = r["arms"]["PREFIX"]
        a = r["arms"]["F1"]
        t = r["tails"][str(z["best"])]
        u = r["tails"][str(a["best"])]
        d = 128 * (u["Y"] - t["Y"]) - (a["rows"] + u["own"] - z["rows"] - t["own"])
        c.update(
            roots=1,
            changed=int(z["best"] != a["best"]),
            positive=int(d > 0),
            negative=int(d < 0),
            signed128=d,
        )
    by[split] = dict(c)
    ct.update(c)
write(
    D / "HISTORICAL116.json",
    dict(
        counts=dict(ct),
        by=by,
        sources={
            str(RUN115 / (s + "115.jsonl")): sha(RUN115 / (s + "115.jsonl"))
            for s in ("CAUSALDEV", "CAUSALTEST")
        },
        scope="actual prior paired utility, not fit to new outcomes",
    ),
)
stage(
    8,
    "Recover actual prior causal action headroom and choose deeper sampling",
    """Re-evaluate prior 32 real paired roots using integer scaled utility. Prior no conditional gain from simple gap/paid gate, so broaden state depth with exact unknown selection; use joint tactical and resource features and a different computation action (two-step focus). No historical outcome reused as new test. Preserve old proof and KG candidates. Scope limited to one fresh development/test and actual arena, no N1 training or GPU.""",
    [D / "HISTORICAL116.json"],
)
stage(
    9,
    "Map fixed checkpoint and paired utility to native and training code",
    """Add separate causal116 flags marker(2^24), no early(2^25), raw(2^26), focus(2^27), adaptive(2^28) on F1 base, fixed cap16/32. Native snapshot contains all arms at t16, cost counts and selected focus index; features computed n,w,exact and actual paid. Train on actual P/C/F interventions using fixed separate root bank; freeze code and data before test, generate coefficient source, rebuild and verify P/C/F controls unchanged on common smoke. New A path executes resident decision, no recompute prefix; compare actual A receipt with chosen fixed policy on heldout roots. Audit exact proof stop independently and physical rows. Paired game arena A/P,A/C,A/F,R/U,C/R; same evaluator and flags as test. No automatic promotion.""",
)
stage(
    10,
    "Close theoretical development and hand off runnable native controller",
    """R1–R10 completed with derived finite model and actual historical evidence. C1–C10 scoped actual native implementation, training, prospective causal test, arena and verification. Serial only, CPU actual, no equality of realized cost or population generalization. No native subagent exposed. No automatic next cycle.""",
)
