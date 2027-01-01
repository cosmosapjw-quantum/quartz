from checkpoint149 import *
from fractions import Fraction as F
from random import Random
from itertools import product

prev = ROOT / "docs/research/quartz_origin148_value_learning_20261204"


def checks():
    rng = Random(149)
    n = 0
    cert = 0
    strict = 0
    flat = 0
    absn = 0
    groupn = 0
    convexn = 0
    for _ in range(12000):
        m = rng.randrange(1, 7)
        p0 = [rng.randrange(1, 12) for i in range(m)]
        q0 = [rng.randrange(1, 12) for i in range(m)]
        p = [F(v, sum(p0)) for v in p0]
        q = [F(v, sum(q0)) for v in q0]
        bs = [
            sorted((rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1)))) for i in range(m)
        ]
        d = [a - b for a, b in zip(p, q)]
        upper = sum(c * (u if c >= 0 else l) for c, (l, u) in zip(d, bs))
        lower = sum(c * (l if c >= 0 else u) for c, (l, u) in zip(d, bs))
        vals = []
        absolute = []
        for v in product(*bs):
            r = lambda z: max(v) - sum(a * b for a, b in zip(z, v))
            dv = r(q) - r(p)
            assert dv == sum(c * y for c, y in zip(d, v))
            vals.append(dv)
            absolute.append(r(q))
        assert upper == max(vals) and lower == min(vals)
        n += 1
        if upper <= 0:
            assert all(v <= 0 for v in vals)
            cert += 1
        strict += upper < 0
        if all(b == [-1, 1] for b in bs):
            assert upper == sum(abs(x) for x in d)
            flat += 1
        a = max(
            (1 - q[j]) * bs[j][1] - sum(q[i] * bs[i][0] for i in range(m) if i != j)
            for j in range(m)
        )
        assert a == max(absolute)
        absn += 1
        alpha = F(1, 3)
        z = [(1 - alpha) * a + alpha * b for a, b in zip(p, q)]
        dz = [a - b for a, b in zip(p, z)]
        assert (
            sum(c * (u if c >= 0 else l) for c, (l, u) in zip(dz, bs)) == alpha * upper
        )
        convexn += 1
        # Native move_to_idx collisions: uniform splitting over equal ids.
        ids = [rng.randrange(max(1, m // 2)) for i in range(m)]
        c = {j: ids.count(j) for j in set(ids)}
        pd = {j: sum(p[i] for i in range(m) if ids[i] == j) for j in c}
        qd = {j: sum(q[i] for i in range(m) if ids[i] == j) for j in c}
        exact = sum(
            (pd[j] - qd[j]) / c[j] * (u if pd[j] >= qd[j] else l)
            for j, (l, u) in zip(ids, bs)
        )
        aggregated = sum(
            (pd[j] - qd[j])
            * sum(
                F(bs[i][1 if pd[j] >= qd[j] else 0], c[j])
                for i in range(m)
                if ids[i] == j
            )
            for j in c
        )
        assert exact == aggregated
        groupn += 1
    write(
        D / "THEORY149.json",
        dict(
            box_cases=n,
            nonincrease_certificates=cert,
            strict_certificates=strict,
            all_unknown_cases=flat,
            absolute_worst_cases=absn,
            uniform_alias_aggregation=groupn,
            linear_mixture_cases=convexn,
            scope="exact rational exhaustive box vertices; box is outer approximation of game-consistent values. Mean bound across roots only, not individual-root guarantee. Exact oracle collapses intervals; sampled policy regret not actual MCTS argmax regret.",
        ),
    )


if __name__ == "__main__":
    if not (D / "STAGES149.jsonl").exists():
        w = read(D / "MATHHARNESS149.json")
        m = w["seq148_proposal"]["masses"]
        w["seq149_proposal"] = dict(
            masses={
                **m,
                **{
                    k: m[v]
                    for k, v in {
                        "BV": "CA",
                        "DV": "CA",
                        "H": "K",
                        "M": "K",
                        "COST_K": "K",
                        "COST_H": "K",
                        "ROBUST": "X",
                    }.items()
                },
            },
            events=[],
            credited={},
            scope="borrowed receipt and duplicate export, historical trial predictor, exact paired regret guard, distinct engineering and strength evidence",
        )
        write(D / "MATHHARNESS149.json", w)
        e = read(prev / "ENGINES148.json")
        assert len(e["lanes"]) == 23
        for k, z in e["external"].items():
            assert sha(z["path"]) == z["sha256"], k
        write(D / "ENGINES149.json", e)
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
        hist = (
            ROOT.parent / "quartz_origin148_value_learning_run_20261204/VALUE148.jsonl"
        )
        assert sha(hist) == read(prev / "TRAIN148.json")["value_sha"]
        write(
            D / "DRIFT149.json",
            dict(
                base=BASE,
                anchors=anchors,
                prior={
                    k: sha(prev / k)
                    for k in (
                        "REPORT148.json",
                        "NEXT148.md",
                        "AUDIT148.json",
                        "MATHHARNESS148.json",
                        "DRIFT148.json",
                    )
                },
                historical_trial_sha=sha(hist),
                historical_p2=read(prev / "DRIFT148.json")["historical_p2"],
                findings=[
                    "148 CA/TL macro1.000863, allocation589697->574188, no speed promotion. K/L optimizer3.464/4.937 seconds; effective acceptance383/384; independent root proxy -0.016%, local surrogate. EA/BA+2.662%, XA/EA+1.401%; natural exact243W5L0D; balanced EA better than XA; S/P78W48L diagnostic. Probe only13 active equal-call exact, regret1->1, no changes. AC/V inactive. P1 actual expected regret reduction per cost, P2 scoped historical C3LI, P3 emergent signatures, P4 actual measured cost. Separate controller and ordinary interior PUCT.",
                    "149 exact paired regret bound rather than absolute robust objective; historical K trial-only feasibility model with family-group CV, no old test data; M actual policy delta guard on informative inner verified intervals/exact references, not an oracle in unknown domains. BV borrowed policy span, DV reuse duplicate interior count. All23 native and real external, 96 prospective probes per small game; bounded balanced exact late Hex/C4 and TTT where classes available. No new P2 strength claim.",
                ],
            ),
        )
    stages = [
        (
            "R01",
            "Lock original decision objective and current evidence",
            "Verified current Origin148 local/remote, original four anchors. Distinguish actual regret, prediction loss and cost. Preserve all23 configurations, real models, old candidates and historical scoped P2.",
        ),
        (
            "R02",
            "Ground robust decision and metareasoning",
            "Mastin/Jaillet/Chin https://arxiv.org/abs/1401.7043 and https://web.mit.edu/jaillet/www/general/rand_mmr_final.pdf sec3.2 randomized minmax regret interval model; adversary sees distribution not sampled move. Hay et al https://proceedings.mlr.press/r10/hay12a.html metalevel Bayesian computation choice; Tolpin/Shimony https://arxiv.org/abs/1207.5536 simple vs cumulative regret. Ren et al https://proceedings.mlr.press/v80/ren18a.html validation weights. Decision-focused learning https://proceedings.mlr.press/v337/yamao26a.html abstract robust regret losses; use direct elementary box derivation, no imported convergence or calibrated posterior. SciSpace https://scispace.com/papers/mcts-based-on-simple-regret-2ceo9n6q5o. Wolfram algebra checked difference expression; exact rational checks independent.",
        ),
        (
            "R03",
            "Define payoff and target identity",
            "True root-perspective WDL v_a in verified [L,U]; p and q legal-action distributions after native alias-uniform splitting. Risk R(p,v)=max v-p dot v. Fit root and aux disjoint from inner histories/features. Inner fixed policy reference built from actual proof intervals plus exact TTT, late Hex, late C4 Pons where feasible; only rows with discriminative exact vector or strict certified dominance. Unknown labels not fabricated. Native prior sampled action risk is distinct from final MCTS choice regret.",
        ),
        (
            "R04",
            "Construct mutations",
            "B/J/E/X/P/S/S5/U/G/D/T/R/L/K/BA/EA/XA preserved. H historical trial feasibility logistic with actual prior K receipts, no future metrics as inputs; leave-one-game-family-out validation, use final frozen ridge/logistic on all historical train trials and skip low predicted probability <=.5, compare to K. M same K proposal plus actual paired interval regret guard on informative inner, no informative rows => K fallback. H and M independent, no hidden oracle in search. BV borrowed selected policy, DV avoids second legacy interior construction preserving exact entire record. New exact probes cap32 prefix12, late-state strata and 96 roots per lane. Balanced exact small domains with actual PB teacher; bounded classes.",
        ),
        (
            "R05",
            "Derive paired robust regret change and scope",
            "For fixed v, R(q,v)-R(p,v)=(p-q) dot v. With Cartesian product of sound intervals, sup difference = sum_i (p_i-q_i)*(U_i if p_i>=q_i else L_i); inf switches endpoints. Tight by choosing endpoints, even when game-consistent set is smaller this is sound upper bound. Equivalently midpoint dot delta + radius dot abs(delta). Convex in q, positively homogeneous along soft mixtures. If upper<=0, no increase for any admissible v. Average bound yields nonincrease of mean sampled-policy regret only on supplied inner rows. All unknown [-1,1] bound = L1 distance; no nontrivial certification, explicitly skip uninformative rows rather than claim universal guarantee. Absolute worst-case regret max_j[(1-p_j)U_j-sum_i!=j p_i L_i] is a different objective and can reward uniformity on unknowns. Alias-uniform splitting: aggregate each shared action id's lower/upper endpoints by arithmetic mean; coefficient delta sign common per id, exact for native split. For K trial probability model p_f(x) under actual historical proposal, expected one-trial gain/cost approximates E[g|x]/cost; feasibility is only proxy, not benefit. H gate tests p_f>.5 to reduce wasted attempts; no off-policy scale optimization claim.",
        ),
        (
            "R06",
            "Check limiting cases, information and control",
            "Exact intervals collapse to true expected regret difference; p=q gives0; strict known dominance transfer improves for every completion. No support for unknown classes by reweighting. Guard relative to actual stable root-only step, not whole training trajectory; tiny tolerance only numerical. Historical K positive proposals selectively observed; H learned conditional acceptance, cannot identify counterfactual untried scales. Cost of obtaining exact inner references charged separately. P3 predicted signatures not targets. Nonequilibrium information processing resource, no literal entropy generation or biological FEP/IIT claim.",
        ),
        (
            "R07",
            "Run finite exact checks",
            "THEORY149.json enumerates box vertices for12000 finite rational instances, absolute and paired regret, alias aggregation and mixture. Wolfram independent symbolic identity. Preserve all-unknown and noncertifying examples.",
        ),
        (
            "R08",
            "Freeze execution scope",
            "All23 fresh seed panels 64/24/24/24, same evaluator, actual 48 training updates 2 seeds, prior17 plus H/M. Fixed inner and outer splits. Frozen historical model before fresh data; actual independent exact/proof guard and ordinary model comparisons. Same trace CA/BV/DV, 1104 reverse pairs, 21 fresh cap256 profiles. Actual native selected model arena, new diagnostic H/K M/K and XA/EA S/P. 96 probes each TTT, Hex, C4; late Hex/C4 exact where feasible, classes balanced only by actual oracle. Real 5 external engines and 4 NN7. No A1 parallel test.",
        ),
        (
            "R09",
            "Map to actual software",
            "ExpansionView references immutable arena slice; no raw policy clone for selected row; full typed replay still verifies legal and exact fact. DV uses existing legacy row count, no dropped consumer fields. Historical logits fit with numpy IRLS group CV; H gating before actual validation; M inner q/p bound recomputed with same native alias semantics. Independent audit verifies data split, model features/weights, actual trials, exact reference identity and all outputs. Direct probe debit match and actual outcomes separate.",
        ),
        (
            "R10",
            "Close theory track",
            "Constructive proof and finite checks complete. Deferred lean legacy field removal (downstream compatibility), generalized Chess960 UCI, production parallel scratch path, dynamic dual price pending informative outcomes. No blanket performance claim.",
        ),
    ]
    done = (
        {
            json.loads(x)["stage"]
            for x in (D / "STAGES149.jsonl").read_text().splitlines()
        }
        if (D / "STAGES149.jsonl").exists()
        else set()
    )
    for st, title, body in stages:
        if st in done:
            continue
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint149.py",
                D / "theory149.py",
                D / "ENGINES149.json",
                D / "DRIFT149.json",
            ]
        if st == "R07":
            fs += [D / "THEORY149.json", D / "theory149.py"]
        commit(st, title, fs)
