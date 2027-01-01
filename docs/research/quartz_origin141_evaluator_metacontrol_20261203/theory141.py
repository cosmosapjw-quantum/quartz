from checkpoint141 import *
from fractions import Fraction as F
import itertools, random

prev = ROOT / "docs/research/quartz_origin140_risk_learning_20261203"


def checks():
    kg = 0
    positive = 0
    bound = 0
    alpha = 0
    # Exact one-sample Beta-Bernoulli model in [-1,1]. Not iid MCTS.
    for n in range(17):
        for k in range(n + 1):
            m = F(2 * k - n, n + 2)
            p = (1 + m) / 2
            mp = F(2 * k - n + 1, n + 3)
            mm = F(2 * k - n - 1, n + 3)
            assert p * mp + (1 - p) * mm == m
            for o in (F(i, 8) for i in range(-8, 9)):
                g = p * max(mp, o) + (1 - p) * max(mm, o) - max(m, o)
                assert 0 <= g <= p * abs(mp - m) + (1 - p) * abs(mm - m)
                kg += 1
                positive += g > 0
    r = random.Random(141)
    for _ in range(10000):
        mu = [F(r.randint(-8, 8), 8) for _ in range(5)]
        e = F(r.randrange(5), 8)
        v = [
            max(F(-1), min(F(1), m + F(r.randint(-int(8 * e), int(8 * e)), 8)))
            for m in mu
        ]
        a = r.randrange(5)
        rr = max(v) - v[a]
        dr = max(mu) - mu[a]
        assert max(F(0), dr - 2 * e) <= rr <= dr + 2 * e
        bound += 1
        # Exact gain lower bound for signed distribution change and TV-constrained alpha.
        p = [F(i + 1, 15) for i in range(5)]
        l = [F(r.randint(-4, 4), 4) for i in range(5)]
        u = [
            r.choice([z for z in (F(-1), F(-1, 2), F(0), F(1, 2), F(1)) if z >= x])
            for x in l
        ]
        b = max(range(5), key=lambda i: l[i])
        q = p.copy()
        for i in range(5):
            if u[i] < l[b]:
                q[b] += q[i]
                q[i] = F(0)
        d = [y - x for x, y in zip(p, q)]
        g = sum(t * (lo if t >= 0 else hi) for t, lo, hi in zip(d, l, u))
        assert g >= 0
        tv = sum(abs(t) for t in d) / 2
        a = min(F(1, 2), F(1, 8) / tv) if tv else F(0)
        assert a * tv <= F(1, 8)
        assert sum((x + a * t) for x, t in zip(p, d)) == 1
        v = [r.choice([lo, hi]) for lo, hi in zip(l, u)]
        assert a * sum(t * z for t, z in zip(d, v)) >= a * g >= 0
        alpha += 1
    # Finite failure-free calibration is not zero population risk.
    assert F(9, 10) ** 12 > F(1, 20)
    # Randomized DAG: incrementally register minimum depths when an initially
    # unexpanded node publishes its complete edge list. Compare fresh DFS after each event.
    cases = 0
    events = 0
    for _ in range(1000):
        N = 12
        edges = [
            sorted(r.sample(list(range(i + 1, N)), r.randrange(min(4, N - i - 1) + 1)))
            for i in range(N)
        ]
        terminal = {i for i in range(1, N) if r.randrange(6) == 0}
        expanded = {0}
        watch = {}
        sticky = False

        def register(i, d):
            nonlocal sticky
            if i in terminal:
                sticky = True
                return
            if d >= 3 or watch.get(i, 4) <= d:
                return
            watch[i] = d
            if i in expanded:
                for j in edges[i]:
                    register(j, d + 1)

        def dfs(i, d):
            return (
                i in terminal
                or d < 3
                and i in expanded
                and any(dfs(j, d + 1) for j in edges[i])
            )

        register(0, 0)
        assert sticky == dfs(0, 0)
        order = list(range(1, N))
        r.shuffle(order)
        for i in order:
            if i in terminal:
                continue
            expanded.add(i)
            if i in watch:
                for j in edges[i]:
                    register(j, watch[i] + 1)
            assert sticky == dfs(0, 0)
            events += 1
        cases += 1
    write(
        D / "THEORY141.json",
        dict(
            beta_kg_cases=kg,
            positive_kg=positive,
            regret_error_cases=bound,
            adaptive_tv_cases=alpha,
            frontier_dags=cases,
            frontier_events=events,
            scope="exact rational and finite synthetic DAG cases; stationary Beta model conditional, reference loss not minimax except exact oracle",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS141.json")
    m = w["seq140_proposal"]["masses"]
    w["seq141_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "V": "V",
                "A": "V",
                "E": "E",
                "N": "E",
                "J": "J",
                "A25": "A25",
                "A50": "A50",
                "A100": "A100",
                "W0": "W0",
                "W50": "W50",
                "D": "A25",
                "DP": "A25",
                "DV": "A25",
                "Selected": "Selected",
                "Z": "Z",
            }.items()
        },
        events=[],
        credited={},
        scope="typed heldout cost/risk and matched learning contrasts; historical masses not probabilities",
    )
    write(D / "MATHHARNESS141.json", w)
    e = read(prev / "ENGINES140.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES141.json", e)
    anchors = {
        s: git("rev-parse", s)
        for s in (
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
        )
    }
    write(
        D / "DRIFT141.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                n: sha(prev / n)
                for n in (
                    "REPORT140.json",
                    "NEXT140.md",
                    "AUDIT140.json",
                    "MATHHARNESS140.json",
                )
            },
            findings=[
                "P1 decision loss per compute; P2 original A1 NN>=30% noninferior target separately; P3 signature emergent, P4 actual thread/child/wall. Prior V Rapfi 1311->756 on24 roots, transfer small NN nearly absent; E 54221->14359 checks but fixed-order timing; A50 TTT small success, hard negative, W0 promising.",
                "V141 calibrates evaluator identity separately; actual same pretrained Rapfi arena and generic all23. Conditional decision loss with fresh child search reference batches replaces arbitrary root top1. No proof from proxy. A141 actual forced-root allocation using Beta proxy, N141 event registry (full materialization and immutable terminals) vs E. Full history exact facts.",
                "Training D adaptive TV correction and policy/value ablation, same optimizer and state set, explicitly charge teacher generation; W0/W50 and A25/50/100 preserved. Equal data/updates not end-to-end equal cost. No literal IIT Phi or physical thermodynamics. No native subagent.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover original objective and 140 evidence",
            "All23 lanes plus real pretrained Rapfi and external references. V evaluator-specific runtime gate; independent conditional decision-loss reference on finite contender set, actual A forced branch experiment, N frontier event registry. Learning D/DP/DV soft TV control, same training data/updates; target generation cost accounting. Original A1 P2 not silently replaced by B64.",
        ),
        (
            "R02",
            "Bind primary decision theory",
            "Tolpin/Shimony https://ojs.aaai.org/index.php/AAAI/article/download/8126/7984 simple regret vs cumulative and myopic failure; Pepels et al https://dke.maastrichtuniversity.nl/m.winands/documents/h-mcts.pdf sec3.1/3.2 root simple regret vs nonstationary tree. Sezener/Dayan https://proceedings.mlr.press/v124/sezener20a.html dynamic VOC. Grill https://proceedings.mlr.press/v119/grill20a.html regularized policy. Callaway https://proceedings.mlr.press/r16/callaway18a.html computational rationality. A is a conditional frozen Beta model not their guarantee.",
        ),
        (
            "R03",
            "Define reference and independent comparison",
            "R_mu(a)=max over fixed contender set mu_b - mu_a. Candidate set union of B64 recommendation, B prefixes12/32, A64, deeper independent B256 recommendation; evaluate successors with two separate fresh B64 searches, root actor sign flip; terminal direct. Native rollout reference uses distinct seeded rollout streams; deterministic Rapfi same evaluator, search seed changes not statistical independence. Use mean and between-batch spread; no missing-arm imputation, no global minimax unless exact oracle. V calibration gate requires no excess mean tolerance loss vs B and no excessive positive paired degradation; charge evaluator work.",
        ),
        (
            "R04",
            "Construct competing mutations",
            "A141 at 12..15 real forced root samples if positive Beta one-step gain; otherwise ordinary PUCT. Include unvisited pseudomean zero, no exact known terminal force. N141 stores min shallow reachability depth and sticky terminal hint, updates only on expansion events; E preflight baseline, compare at128 with reversed order. V uses slot/share thresholds per native evaluator and prior small B model identity, frozen separately. L candidates B/A25/A50/A100/W0/W50/D/DP/DV. D alpha min(.5,.125/TV) only positive robust gain, DP policy only DV value only; if value exact but no policy gain use .25 value mix. Same state weighting W0/W50.",
        ),
        (
            "R05",
            "Derive conditional decision-regret and allocation",
            "If simultaneous |mu-v|<=e on contender set, |R_mu(a)-R_v(a)|<=2e. Excludes all other legal actions, empirical spread not confidence interval. Beta(1,1) stationary binary +/-1 model with effective fractional counts w=nQ: m=w/(n+2), m±=(w±1)/(n+3), P±=(1±m)/2. Conditional expected m'=m; one-step KG=P+ max(m+,o)+P- max(m-,o)-max(m,o)>=0 by Jensen, o best other. Actual MCTS returns correlated/nonstationary, so heuristic, not true VOC. Force actual one iteration with observed N/W debit, no artificial sample. Adaptive teacher gain min_v d·v = sum positive d L + negative d U, TV alpha bound. Pointwise no regression, student not guaranteed.",
        ),
        (
            "R06",
            "Derive event registry invariants",
            "No PW, expanded nodes fully materialized, monotone links and immutable terminal_value. Register min root-reachable depth<3, recursively discover links when shorter path found, observe every newly expanded reachable node including TT aliases reached through deeper path. Sticky terminal indicator iff terminal hint reachable <=3 after every event; induction on append-only graph. Registry keyed by arena address only within same engine, no pointer deref as key, proof remains independent full history. If assumptions fail, reject experimental arm. FEP-inspired instrumental loss, cognitive rational stopping, no biological equivalence.",
        ),
        (
            "R07",
            "Execute exact checks",
            "THEORY141 finite rational Beta, error and TV checks; randomized DAG event reachability compared at every expansion; no iid claim for MCTS.",
        ),
        (
            "R08",
            "Freeze bounded panels",
            "96 train/24 calibration/24 test native roots per lane; 2 seeds actual training. Separate old 140 B model calibration/test for evaluator-specific V transfer, and actual pretrained Rapfi color pairs from new seeds. New training selection calibration only. Reference child probes on fixed contenders, B256 finite target; separate exact/external. E/N128 repeat reversed on same roots, charge index events and work. Arena caps explicitly censor. P2 A1 separately unresolved.",
        ),
        (
            "R09",
            "Bind executable contract",
            "Opt-in hetero141 native module reuses all adapters, same evaluator; actual root forced samples and event registry using existing select_in_place_filtered/expand/backprop; assert root visit increments. Candidate reference and V stop receipt, timing with randomized/reversed E/N128, native model readback. Independent numerical reconstruction, external references and X1 fixtures. No default.",
        ),
        (
            "R10",
            "Close theory track",
            "R1-R10 constructed and checked. C track implements and executes panels, training, same pretrained Rapfi games, independent checks and publication. Bayesian true posterior, exact P2 A1, global noninferiority, full lifetime memory price and permanent footprint remain unresolved.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint141.py",
                D / "theory141.py",
                D / "ENGINES141.json",
                D / "DRIFT141.json",
            ]
        if st == "R07":
            fs += [D / "THEORY141.json"]
        commit(st, title, fs)
