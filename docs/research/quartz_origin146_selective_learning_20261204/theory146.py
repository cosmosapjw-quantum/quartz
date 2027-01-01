from checkpoint146 import *
from fractions import Fraction as F
from random import Random
import itertools

prev = ROOT / "docs/research/quartz_origin145_expansion_learning_20261204"


def checks():
    r = Random(146)
    n = 0
    conflict = 0
    cap = 0
    finite = 0
    reject = 0
    dot = lambda x, y: sum(a * b for a, b in zip(x, y))
    # Exact rational projection onto the halfspace g_R . z >= 0.
    for _ in range(12000):
        g = [F(r.randrange(-8, 9), 8) for i in range(5)]
        a = [F(r.randrange(-8, 9), 8) for i in range(5)]
        gg = dot(g, g)
        ga = dot(g, a)
        z = a if ga >= 0 or gg == 0 else [u - ga / gg * v for u, v in zip(a, g)]
        assert dot(g, z) >= 0
        assert dot(z, z) <= dot(a, a)
        if ga < 0:
            assert dot(g, z) == 0
            conflict += 1
        d = [u + F(1, 2) * v for u, v in zip(g, z)]
        assert dot(g, d) >= gg
        n += 1
        # Exact positive-definite quadratic root loss around current theta; Hessian diag <=2.
        H = [F(r.randrange(1, 17), 8) for i in range(5)]
        dd = dot(d, d)
        L = max(H)
        if gg and dd:
            eta = min(F(1, 10), dot(g, d) / (L * dd))
            delta = -eta * dot(g, d) + eta * eta / 2 * sum(
                h * v * v for h, v in zip(H, d)
            )
            assert delta <= -eta * dot(g, d) / 2
            finite += 1
            base = -eta * gg + eta * eta / 2 * sum(h * v * v for h, v in zip(H, g))
            if delta > base:
                reject += 1
                delta = base
            assert delta <= base
    # Pair reweighting capped per root, class correction never creates missing classes.
    for _ in range(5000):
        labels = [r.choice((-1, 0, 1)) for i in range(r.randrange(1, 5))]
        factors = {i: F(r.randrange(1, 9)) for i in (-1, 0, 1)}
        w = [F(1, 2) * factors[v] / sum(factors[u] for u in labels) for v in labels]
        assert sum(w) == F(1, 2) and min(w) > 0
        cap += 1
    # Finite switching penalty threshold exact comparison.
    switches = 0
    for x, y, k in itertools.product(range(11), range(11), range(6)):
        scores = [F(x, 100), F(y, 100) - F(k, 100)]
        choose = 1 if scores[1] > max(scores[0], 0) else 0
        if choose:
            assert y - x > k
            switches += 1
    write(
        D / "THEORY146.json",
        dict(
            projection_cases=n,
            conflicts=conflict,
            smooth_descent_cases=finite,
            guard_reject_cases=reject,
            cluster_weight_cases=cap,
            switching_cases=11 * 11 * 6,
            switch_threshold_cases=switches,
            scope="exact rational finite check; projection first-order, root guard finite actual empirical training loss only, no generalization guarantee",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS146.json")
    m = w["seq145_proposal"]["masses"]
    w["seq146_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "M0": "M0",
                "OS": "OS",
                "OX": "OX",
                "LX": "OX",
                "J": "J",
                "E": "E",
                "X": "X",
                "P": "P",
                "U": "X",
                "G": "X",
                "W": "X",
                "A": "A",
                "AH": "A",
                "V": "V",
                "C3LI": "C3LI",
                "Selected": "Selected",
            }.items()
        },
        events=[],
        credited={},
        scope="matched lazy export, protected actual root step, exact class diagnostics, switching mutation",
    )
    write(D / "MATHHARNESS146.json", w)
    e = read(prev / "ENGINES145.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES146.json", e)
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
        D / "DRIFT146.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT145.json",
                    "NEXT145.md",
                    "AUDIT145.json",
                    "MATHHARNESS145.json",
                    "DRIFT145.json",
                )
            },
            historical_p2=read(prev / "DRIFT145.json")["historical_p2"],
            findings=[
                "Origin145 X/E same-state local exact MSE .762207->.298258, root macro+1.492%, P/X root -1.460%, only six heldout losses and zero draws. Eager export CPU4.067s; real feedback 3213 switches, 450/489 full horizon, 5 changed final decisions. Original root-specific controller and P1 regret/cost, P3 emergent signatures, P4 measured clocks preserved. Historical C3LI scoped P2 not new result.",
                "146 priority lazy materialization with exact path and actual paid identity, matched eager export record parity; protected root gradient actual SGD step with guard and auxiliary value-only control; class-balanced actual TTT oracle panel separate from main. All23 fresh native configs and real Rapfi, compatible external engines; no new A1 parallel trial or literal physical entropy claim. A/AH switching mutation, separate equal physical debit controls, finite reference diagnostic, no calibrated global posterior; V inactive.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Lock science question and historical contract",
            "Use current verified Origin145; test lazy export and label-selective gradient controller without altering MCTS N/W. All23 configurations, same evaluator, actual training. Preserve historical C3LI P2 scope and separate new results.",
        ),
        (
            "R02",
            "Ground auxiliary gradients and bounded control",
            "Yu et al https://arxiv.org/html/2001.06782v4 section2.3 projection against conflicting gradient; their symmetric PCGrad differs from protected root task. Du et al https://scispace.com/papers/adapting-auxiliary-losses-using-gradient-similarity-1b0mxbr80q cosine-based auxiliary weighting; do not transfer convergence theorem to this implementation. Ortega/Braun https://link.springer.com/article/10.1186/2194-3206-2-2 eq7-9 information cost. Callaway https://arxiv.org/html/1711.06892v3 metalevel MDP. Wolfram checked projection dot identity and squared expansion.",
        ),
        (
            "R03",
            "Define physical search and training states",
            "Raw first-expansion path typed receipt paid ordinal, raw legal prior, actor, value. LX validate actual path and legal policy for all, keep scalar facts, depth and actor for pairing, materialize selected only. B/J/E/X/P retained, U value-only auxiliary, G protected update, W class-weighted protected update. Empirical root risk is actual differentiable root training loss, not oracle root regret.",
        ),
        (
            "R04",
            "Construct competing mutations",
            "Eager OX vs lazy LX same chosen pairs and all semantic receipts. Use same full-batch SGD for B,J,E,X,P,U,G,W to make update direction interpretable; rate .08, 48 updates. U ordinary value-only, G projection+root-only actual trial guard, W inverse frequency within each parent, same mass; no claim class balance if absent. Exact small-domain TTT balanced new roots via independent exhaustive minimax, exclude main-panel histories/features and use real native root B64 labels; train separate B/E/X/G oracle experiment. A actual feedback vs AH switching margin .02 and C/CH exact-call control; V inactive, reference coverage exact small subset and finite rollout. No forced selection.",
        ),
        (
            "R05",
            "Derive protected update and information identities",
            "Let g=grad R, a=grad A, z=a-min(0,g·a)/||g||² g for ||g||>0, else z=a. Then g·z=max(g·a,0), ||z||<=||a||, d=g+beta z satisfies g·d>=||g||². For L-smooth R, R(theta-eta d)<=R(theta)-eta*g·d+L eta²||d||²/2; if eta<=g·d/(L||d||²) guaranteed decrease at least eta*g·d/2. Projection not enough for finite step; compare actual trial root loss to same root-only trial, reject if worse. No validation/test gradient used. Root-only trial may itself increase loss; guard guarantees relative only, report actual increases. For known optimal support T, q=p(.|T), KL(q||p)=-ln p(T) when p(T)>0, soft policy transfer monotonic exact expected value but no generalization theorem. Class weight beta*c_y/sum_{j in parent}c_yj preserves parent mass. If class absent no reweighting creates it.",
        ),
        (
            "R06",
            "Check limits and control interpretation",
            "Zero g: projection undefined, use a and guard; finite arithmetic tolerance explicit. SGD no momentum or Adam preconditioner, guard checks actual finite trial, no unproved optimizer invariance. Gradient alignment is local root objective surrogate, not causal playing-strength estimate. Switching penalty changes effective Bellman surrogate, fixed .02 utility units not calibrated CPU; test actual CPU and physical evaluator. Information-theoretic free energy is KL-regularized control over specified probability measures; nonequilibrium computational process not physical entropy production, no biological FEP/IIT claim.",
        ),
        (
            "R07",
            "Run finite exact checks",
            "THEORY146.json rational projection, smooth positive-definite quadratic descent bound and root-only guard, parent weights and switching threshold. Independently Wolfram projection identity. Preserve failures as evidence.",
        ),
        (
            "R08",
            "Freeze prospective experiments",
            "64 train/24 calibration/24 acceptance/24 test all23 (same prior design, fresh seeds), 48 SGD steps two matched seeds, B/J/E/X/P/U/G/W. Select only if >=1% both-seed vs B and nonnegative vs E and J; heldout exact/finite root and class strata. Paired OX/LX reverse timing with M0/OS, capture/export/JSON time. A/AH actual same-call C/CH in fit/test; exact 40 roots; actual trained model and native games. Balanced TTT 24 per class per split if unique fresh features, no general population inference. V off, no A1 rerun.",
        ),
        (
            "R09",
            "Map executable interfaces",
            "Add LX to opt-in native module; replay validation, lazy metadata and selected exact/ordinary indices, check full equality with OX. Native balanced panel CLI consumes independently selected legal histories, runs actual B64. Training root-only trial and projected auxiliary trial, record dot/norm, guard action, optimizer CPU; independent gradient replay subset and NumPy model loss. MathHarness separate cost, value-only and protected controls.",
        ),
        (
            "R10",
            "Seal bounded theory and implementation",
            "Finite derivation and verification complete. Deferred production parallel integration, allocator measurement, broad class-balanced domains beyond TTT, truly calibrated outcome-based V and dual-price controller. No default promotion. Stagewise evidence snapshots and recoverable Git publication.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint146.py",
                D / "theory146.py",
                D / "ENGINES146.json",
                D / "DRIFT146.json",
            ]
        if st == "R07":
            fs += [D / "THEORY146.json"]
        commit(st, title, fs)
