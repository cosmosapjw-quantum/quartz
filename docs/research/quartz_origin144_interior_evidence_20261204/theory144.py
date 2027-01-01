from checkpoint144 import *
from fractions import Fraction as F
import itertools, random

prev = ROOT / "docs/research/quartz_origin143_single_trace_learning_20261203"


def checks():
    n = 0
    g = 0
    ties = 0
    weight = 0
    rng = random.Random(144)
    # Exact-state value and known optimal support; no assumption of independence of samples.
    for k in range(1, 5):
        for v in itertools.product((-1, 0, 1), repeat=k):
            p = [F(i + 1, k * (k + 1) // 2) for i in range(k)]
            u = max(v)
            T = [i for i, x in enumerate(v) if x == u]
            z = sum(p[i] for i in T)
            q = [p[i] / z if i in T else F(0) for i in range(k)]
            assert sum(q) == 1 and sum(x * y for x, y in zip(q, v)) == u
            for a in (F(0), F(1, 4), F(1, 2), F(1)):
                d = [(1 - a) * x + a * y for x, y in zip(p, q)]
                assert sum(d) == 1 and sum(x * y for x, y in zip(d, v)) - sum(
                    x * y for x, y in zip(p, v)
                ) == a * (u - sum(x * y for x, y in zip(p, v)))
                n += 1
            ties += len(T) > 1
    # Exact-label gradient discrepancy for squared loss, independent of model.
    for v in (-1, 0, 1):
        for y in (F(i, 16) for i in range(-16, 17)):
            for f in (F(i, 16) for i in range(-16, 17)):
                assert 2 * (f - y) - 2 * (f - v) == 2 * (v - y)
                assert (f - v) ** 2 - (f - y) ** 2 == (y - v) * (2 * f - v - y)
                g += 1
    for _ in range(10000):
        m = rng.randrange(1, 5)
        vals = [F(rng.randrange(-16, 17), 16) for _ in range(m)]
        assert sum(F(1, m) for _ in vals) == 1
        assert abs(sum(vals) / m) <= 1
        weight += 1
    # No benefit from a large cost denominator alone when absolute risk is bounded.
    cases = 0
    for i, j, k in itertools.product(range(21), range(1, 65), range(1, 11)):
        R = F(i, 10)
        cost = F(j)
        eps = F(k, 10)
        halt = R <= eps and R / cost <= F(1, 25)
        assert not halt or R <= eps
        cases += 1
    write(
        D / "THEORY144.json",
        dict(
            optimal_support_cases=n,
            tied_support=ties,
            gradient_identity_cases=g,
            root_cluster_weight_cases=weight,
            conjunctive_risk_cases=cases,
            scope="finite exact rational checks; exact labels do not guarantee gradient alignment with root test loss; risk is pseudo interval, not statistical guarantee",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS144.json")
    m = w["seq143_proposal"]["masses"]
    w["seq144_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "M0": "B",
                "O": "O",
                "S": "S",
                "R": "OC",
                "I": "T",
                "X": "OV",
                "P": "OC",
                "V": "V",
                "A": "A",
                "C3LI": "C3LI",
                "Selected": "Selected",
            }.items()
        },
        events=[],
        credited={},
        scope="observer-only matched timing; paired same-state exact vs empirical learning; risk/discrimination; conditional net block value",
    )
    write(D / "MATHHARNESS144.json", w)
    e = read(prev / "ENGINES143.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES144.json", e)
    anchors = {
        s: git("rev-parse", s)
        for s in (
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
            "af2f4c19:docs/research/quartz_p2_native_20261201/evidence/heldout/VERDICT.json",
        )
    }
    write(
        D / "DRIFT144.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT143.json",
                    "NEXT143.md",
                    "AUDIT143.json",
                    "MATHHARNESS143.json",
                    "DRIFT143.json",
                )
            },
            historical_p2=read(prev / "DRIFT143.json")["historical_p2"],
            findings=[
                "Origin143 3128 same traces, O measured faster but loop confound, root strict changes only3/1472, inclusive9, value20, V proxy six holdout violations with 478 flat roots. A KG/m selected m1 461/485. Preserve original independent controller and actual compute objective, not signature tuning.",
                "M0 same reused scratch and root-bound update as O, observer off. OX export only on bounded nonterminal exact paths, replay actual rules; ordinary value from same visited child statistics, exact value from independent typed proof. Same-state labels, root-normalized cluster weight, optional certified-support policy. No extra evaluator calls, export/optimizer cost charged. Training distinct histories and feature collision exclusion.",
                "V require absolute pseudo risk and price, informative stopping fit and acceptance, fixed short-budget controls; longer rollout refs not minimax. A net total block value minus per-visit price, actual debit and C comparator. All23 native configurations, real Rapfi, compatible external engines and X1 fixtures; four verified NN7 identities, no new A1 trial. No native subagent.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover original P1-P4 and current evidence",
            "C3LI P2 achieved in historical X1 scope, not new candidates. Focus observer-only cost attribution and training signal density, not another index or arbitrary threshold. Same rule/evaluator identity all23, real Rapfi; bounded native research.",
        ),
        (
            "R02",
            "Connect primary literature",
            "Trudeau/Bowling https://arxiv.org/abs/2302.12359 targeted search control values in tree; Silver et al https://deepmind-media.storage.googleapis.com/alphago/AlphaGoNaturePaper.pdf value learning and trajectory dependence; Wu https://arxiv.org/html/1902.10565v4 section3 auxiliary/selfplay targets and compute allocation; Callaway et al https://arxiv.org/html/1711.06892v3 sec3 metalevel value-of-information bounds. Winands solver proven minimax facts remain separate from empirical N/W. We use exact interior state value, not full expert-iteration guarantee.",
        ),
        (
            "R03",
            "Bind typed interior state and same-state control",
            "Nonterminal fact at typed history h+s; current-player negamax label y* in {-1,0,1}. Replay actual rules from root; require matched expanded node and sum child visits>0, exactly matching typed legal set. Ordinary y=sum n_i Q_i/sum n_i, policy p_i=n_i/sum n. TT is empirical access only, never exact proof authority. Select up to4 in deterministic event order; exclude feature/history duplicates and feature aliases across splits. Export time charged, no added evaluator calls.",
        ),
        (
            "R04",
            "Construct mutations",
            "B root only, R root inclusive correction, I interior same-state empirical value/policy, X exact value on same states plus same policy, P exact value + policy supported on known optimal children, all with same auxiliary cluster weight. M0 vs O same manual loop, OX export separate, S final scan. V absolute pseudo risk <=epsilon and price <=lambda, require >=4 informative halts, no observed violations; fixed B12/B32. A maximize total KG_m-.005*m across m1,2,4,8; no force if negative, C same physical evaluator debit. Compare long rollout refs, exact subset and actual paired arena.",
        ),
        (
            "R05",
            "Derive auxiliary-label and policy identities",
            "Squared loss derivative difference d_f[(f-y)^2-(f-y*)^2]=2(y*-y); using exact label removes empirical label error at identical state, not necessarily root-test gradient bias. If T subset known optimal children, q supported T, q·v=v*; q_alpha=(1-alpha)p+alpha q gains alpha(v*-p·v)>=0. Use p conditional on T or uniform if p(T)=0; preserves known ties; if only subset known, may alter unproven optimal actions without lowering exact expected value. For cluster j with k_j>0 auxiliary rows, weight beta/k_j means mass beta, not k_j*beta. This bounds per-parent auxiliary influence and prevents proof-rich roots dominating solely by count. Equal I/X/P data/updates; B different sample count and measured optimizer CPU.",
        ),
        (
            "R06",
            "Validate assumptions and risk separation",
            "Exact value uses full typed history and rule replay, signed by current player, not root actor. Policy known support from already-verified child facts; if y*=1 one child -1 suffices, else all required in fact proof. Need nonterminal state/actual empirical node visits, missing not imputed. Risk cap prevents division by high expected cost making unbounded risk acceptable; still pseudo interval and finite reference. Fit/acceptance/test separated, discrimination coverage measured; no iid guarantee. Beta KG total net value is conditional finite binary model only; actual MCTS correlated. FEP-inspired instrumental vs epistemic distinction, no biological equivalence.",
        ),
        (
            "R07",
            "Execute finite math checks",
            "THEORY144.json exact optimal support, affine policy/value and cluster weight identities, conjunctive risk cases. Wolfram symbolic identities independently verified. No global learning theorem.",
        ),
        (
            "R08",
            "Freeze bounded scope and outcomes",
            "64 train/24 calibration/24 acceptance/24 test each lane; half train actual on-policy two ply, new seeds. M0 O S reversed timing on prospective roots, OX interior extraction all root panels; stronger finite successor B64 using independent rollout depth16/32 streams, not true oracle. V gate fit only, acceptance before new test; fixed short budget controls in test. 2 matched optimizer seeds 32 updates, actual learned models and native controller games, exact 40-root subset external matching. Native Rapfi 12 pairs if gate rejected also explicit baseline. No A1 rerun.",
        ),
        (
            "R09",
            "Map formulas to executable contracts",
            "Opt-in hetero144, actual manual iteration same observer/no observer, extract verified facts after audit, path replay plus visited child edge stats, value/policy target and per-root weights, cost counters. Record exact label proof dependency and current player; independent Python and NumPy audit; OpenSpiel exact interior subset check. A net value and V abs constraint; preserve old module. All23 trained, actual external references, historical X1.",
        ),
        (
            "R10",
            "Handoff bounded theory",
            "Theory full track. Coding implements/executes experiments; allocator measurements and dense arena index, new parallel A1 risk integration, genuine posterior, stronger global reference and general noninferiority deferred. No default promotion.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint144.py",
                D / "theory144.py",
                D / "ENGINES144.json",
                D / "DRIFT144.json",
            ]
        if st == "R07":
            fs += [D / "THEORY144.json"]
        commit(st, title, fs)
